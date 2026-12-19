"""Phase 3: gradient-boosted trees with a Poisson loss.

Run:
    uv run python -m claims_freq.gbm --tune   # Optuna search -> reports/lgbm_best_params.json
    uv run python -m claims_freq.gbm             # fit all models with the saved params, compare

Trees do not need one-hot encoding, bands or logs: they split on raw values and on categories
directly. So the tree models get the raw columns, with the text columns as pandas categories.
"""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from claims_freq.data import load_clean_split
from claims_freq.evaluate import poisson_deviance
from claims_freq.features import RAW_FEATURES
from claims_freq.model import REPORTS, FitResult, compare, fit_dummy, fit_glm

SEED = 0
PARAMS_FILE = REPORTS / "lgbm_best_params.json"
MAX_ROUNDS = 5000
EARLY_STOP = 100

# Fixing the category lists means "B12" maps to the same internal code in every dataset
# (train, test, a subsample, or one policy sent to the API).
CATEGORIES = {
    "Area": list("ABCDEF"),
    "VehBrand": ["B1", "B10", "B11", "B12", "B13", "B14", "B2", "B3", "B4", "B5", "B6"],
    "VehGas": ["Diesel", "Regular"],
    "Region": [
        "R11", "R21", "R22", "R23", "R24", "R25", "R26", "R31", "R41", "R42", "R43",
        "R52", "R53", "R54", "R72", "R73", "R74", "R82", "R83", "R91", "R93", "R94",
    ],
}  # fmt: skip


def to_tree_frame(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Raw features with text columns as fixed-level categoricals (unknown levels become NaN)."""
    out = df[features or RAW_FEATURES].copy()
    if "VehGas" in out:
        out["VehGas"] = out["VehGas"].astype(str).str.strip("'")
    for col, levels in CATEGORIES.items():
        if col in out:
            values = out[col].astype(str)
            out[col] = pd.Categorical(values.where(values.isin(levels)), categories=levels)
    for col in ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]:
        if col in out:
            out[col] = out[col].astype(float)
    return out


class TreeModel:
    """Wraps a tree regressor so it accepts the raw policy table, like the GLM pipeline does."""

    def __init__(
        self,
        model: HistGradientBoostingRegressor | lgb.LGBMRegressor,
        features: list[str] | None = None,
    ) -> None:
        self.model = model
        self.features = features or RAW_FEATURES

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predicted claim frequency (claims per policy-year)."""
        return self.model.predict(to_tree_frame(df, self.features))


def fit_hgb(train: pd.DataFrame) -> FitResult:
    """scikit-learn HistGradientBoosting with Poisson loss and its built-in early stopping."""
    hgb = HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        categorical_features="from_dtype",
        random_state=SEED,
    )
    start = time.perf_counter()
    hgb.fit(to_tree_frame(train), train["Frequency"], sample_weight=train["Exposure"])
    return FitResult("HistGradientBoosting", TreeModel(hgb), time.perf_counter() - start)


def lgbm_base_params() -> dict:
    """Settings shared by every LightGBM fit (not tuned)."""
    return {
        "objective": "poisson",
        "random_state": SEED,
        "deterministic": True,
        "force_row_wise": True,
        "subsample_freq": 1,
        "verbose": -1,
    }


def make_lgbm(params: dict, n_estimators: int = MAX_ROUNDS) -> lgb.LGBMRegressor:
    """LightGBM Poisson regressor from tuned params."""
    return lgb.LGBMRegressor(n_estimators=n_estimators, **lgbm_base_params(), **params)


def fit_lgbm_early_stopped(
    params: dict, fit: pd.DataFrame, valid: pd.DataFrame, max_rounds: int = MAX_ROUNDS
) -> tuple[lgb.LGBMRegressor, float]:
    """Fit on `fit` until validation deviance stops improving; return model and that deviance."""
    model = make_lgbm(params, n_estimators=max_rounds)
    model.fit(
        to_tree_frame(fit),
        fit["Frequency"],
        sample_weight=fit["Exposure"],
        eval_X=to_tree_frame(valid),
        eval_y=valid["Frequency"],
        eval_sample_weight=[valid["Exposure"]],
        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
    )
    pred = model.predict(to_tree_frame(valid), num_iteration=model.best_iteration_)
    return model, poisson_deviance(valid["Frequency"], pred, valid["Exposure"])


# The search space: the knobs that control tree size, step size and randomisation.
SEARCH_SPACE: dict[str, FloatDistribution | IntDistribution] = {
    "learning_rate": FloatDistribution(0.01, 0.2, log=True),
    "num_leaves": IntDistribution(8, 256, log=True),
    "min_child_samples": IntDistribution(20, 2000, log=True),
    "subsample": FloatDistribution(0.5, 1.0),
    "colsample_bytree": FloatDistribution(0.5, 1.0),
    "reg_lambda": FloatDistribution(1e-3, 10.0, log=True),
}


def suggest_params(trial: optuna.Trial) -> dict:
    """Draw one candidate setting from SEARCH_SPACE."""
    params = {}
    for name, d in SEARCH_SPACE.items():
        if isinstance(d, IntDistribution):
            params[name] = trial.suggest_int(name, d.low, d.high, log=d.log)
        else:
            params[name] = trial.suggest_float(name, d.low, d.high, log=d.log)
    return params


def tune_lgbm(train: pd.DataFrame, n_trials: int = 50, max_rounds: int = MAX_ROUNDS) -> dict:
    """Optuna (TPE) search on a validation split carved from train; the test set is never used.

    Returns the best params plus `n_estimators`, the early-stopped number of trees.
    """
    fit, valid = train_test_split(train, test_size=0.2, random_state=SEED)

    def objective(trial: optuna.Trial) -> float:
        model, dev = fit_lgbm_early_stopped(suggest_params(trial), fit, valid, max_rounds)
        trial.set_user_attr("n_estimators", int(model.best_iteration_))
        return dev

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    trials = study.trials_dataframe()
    trials.to_csv(REPORTS / "lgbm_optuna_trials.csv", index=False)
    best = study.best_trial
    print(f"Best validation deviance {best.value:.5f} (trial {best.number} of {n_trials})")
    return {**best.params, "n_estimators": best.user_attrs["n_estimators"]}


def param_importance(trials_csv: Path) -> pd.Series:
    """fANOVA importance: share of the variation in validation deviance explained by each knob."""
    trials = pd.read_csv(trials_csv)
    trials = trials[trials["state"] == "COMPLETE"]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    for _, row in trials.iterrows():
        params = {name: row[f"params_{name}"] for name in SEARCH_SPACE}
        params = {k: int(v) if isinstance(SEARCH_SPACE[k], IntDistribution) else float(v)
                  for k, v in params.items()}  # fmt: skip
        study.add_trial(
            optuna.trial.create_trial(params=params, distributions=SEARCH_SPACE, value=row["value"])
        )
    importance = optuna.importance.get_param_importances(
        study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=SEED)
    )
    return pd.Series(importance, name="importance")


def load_params(path: Path = PARAMS_FILE) -> dict:
    """Tuned LightGBM params saved by `--tune`."""
    return json.loads(path.read_text())


def fit_lgbm(
    train: pd.DataFrame,
    params: dict,
    features: list[str] | None = None,
    name: str = "LightGBM (tuned)",
) -> FitResult:
    """Refit LightGBM on the whole training set with the tuned params and tree count."""
    params = dict(params)
    features = features or RAW_FEATURES
    model = make_lgbm(params, n_estimators=params.pop("n_estimators"))
    start = time.perf_counter()
    model.fit(to_tree_frame(train, features), train["Frequency"], sample_weight=train["Exposure"])
    return FitResult(name, TreeModel(model, features), time.perf_counter() - start)


def main() -> None:
    """Tune (optionally), fit all four models on the fixed split, print and save the comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", help="run the Optuna search first")
    parser.add_argument("--trials", type=int, default=50)
    args = parser.parse_args()

    train, test = load_clean_split()
    REPORTS.mkdir(exist_ok=True)
    if args.tune:
        start = time.perf_counter()
        params = tune_lgbm(train, args.trials)
        print(f"Tuning took {time.perf_counter() - start:.0f} s")
        PARAMS_FILE.write_text(json.dumps(params, indent=2) + "\n")
    trials_csv = REPORTS / "lgbm_optuna_trials.csv"
    if trials_csv.exists():
        print("Hyperparameter importance (fANOVA):")
        print(param_importance(trials_csv).round(3).to_string())
    params = load_params()
    print("LightGBM params:", params)

    results = [fit_dummy(train), fit_glm(train), fit_hgb(train), fit_lgbm(train, params)]
    print(f"HGB stopped after {results[2].model.model.n_iter_} trees")
    table = compare(results, train, test)
    print(table.round(4).to_string())
    table.round(6).to_csv(REPORTS / "gbm_results.csv")
    print(f"Saved {REPORTS / 'gbm_results.csv'}")


if __name__ == "__main__":
    main()
