import pandas as pd

from claims_freq.data import split
from claims_freq.features import RAW_FEATURES
from claims_freq.gbm import fit_hgb, fit_lgbm, to_tree_frame, tune_lgbm
from claims_freq.model import compare, fit_dummy

SMALL_PARAMS = {
    "learning_rate": 0.1,
    "num_leaves": 8,
    "min_child_samples": 50,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "n_estimators": 50,
}


def test_tree_frame_types(policies):
    x = to_tree_frame(policies)
    assert list(x.columns) == RAW_FEATURES
    assert isinstance(x["Region"].dtype, pd.CategoricalDtype)
    assert not x[["Area", "VehGas", "Region"]].isna().any().any()


def test_tree_frame_unknown_level_is_missing_not_error(policies):
    one = policies.head(1).assign(Region="R99")
    assert to_tree_frame(one)["Region"].isna().all()


def test_boosting_beats_constant_and_predicts_positive(policies):
    train, test = split(policies)
    results = [fit_dummy(train), fit_hgb(train), fit_lgbm(train, SMALL_PARAMS)]
    table = compare(results, train, test)
    base = table.loc["Constant mean", "test_deviance"]
    assert table.loc["HistGradientBoosting", "test_deviance"] < base
    assert table.loc["LightGBM (tuned)", "test_deviance"] < base
    assert (results[2].model.predict(test) > 0).all()


def test_tuning_runs_and_returns_tree_count(policies, tmp_path, monkeypatch):
    monkeypatch.setattr("claims_freq.gbm.REPORTS", tmp_path)
    params = tune_lgbm(policies, n_trials=2, max_rounds=30)
    assert params["n_estimators"] >= 1
    assert (tmp_path / "lgbm_optuna_trials.csv").exists()
