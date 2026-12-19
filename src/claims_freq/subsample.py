"""Phase 5: how much training data does the tuned LightGBM really need?

Run:
    uv run python -m claims_freq.subsample                     # full grid (~15-25 minutes)
    uv run python -m claims_freq.subsample --fractions 0.01 0.05 --seeds 0 1   # quick look

For each training fraction (1%, 5%, 10%, 25%, 100%), sampling method and seed we draw a
subsample of the training set, fit LightGBM with the tuned settings, and score it on the same
fixed test set. Methods:

- random:      simple random sample of policies, no replacement.
- stratified:  the same fraction drawn separately from claim and no-claim policies, so the
               subsample has exactly the training set's share of claim policies (5.0%).
- balanced:    claim policies over-represented (20% of the subsample instead of 5%), then
               reweighted so the model still learns the true claim frequency (see below).
- balanced_unweighted: the same subsample without the reweighting, to show why it is needed.

Why the reweighting works. Write N_c, N_0 for the number of claim / no-claim policies in the
full training set and n_c, n_0 for how many we drew. Each drawn claim policy "stands for"
N_c / n_c policies, each no-claim policy for N_0 / n_0. Multiplying every policy's exposure
weight by that factor makes the weighted sums in the Poisson loss equal, on average, to the
sums over the full training set. The fitted frequency level is therefore unbiased, while the
model sees many more claims per row, which is where the information about risk lives.
(Without the weights the model sees 4x too many claims and over-predicts frequency.)

Recalibration: trees fitted on few rows over-react to the claims they happen to see, so even
with correct weights the out-of-sample level can drift (balanced samples over-predicted by
about 13% before this step). After fitting, every model's predictions are multiplied by
observed / predicted claims on its own held-out 20%. Both raw and recalibrated numbers are
saved.

Number of trees: each subsample is split 80/20 and LightGBM stops adding trees when the
held-out 20% stops improving. A 5,000-row sample cannot support the 839 trees tuned on
500,000 rows, and an analyst who only had the subsample would have to choose this way too.
"""

import argparse
import time

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from claims_freq.data import load_clean_split
from claims_freq.evaluate import FIGURES, REPORTS, gini, poisson_deviance, total_claims_ratio
from claims_freq.gbm import EARLY_STOP, MAX_ROUNDS, lgbm_base_params, load_params, to_tree_frame

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FRACTIONS = [0.01, 0.05, 0.10, 0.25, 1.00]
METHODS = ["random", "stratified", "balanced", "balanced_unweighted"]
SEEDS = [0, 1, 2, 3, 4]
BALANCED_CLAIM_SHARE = 0.20

METHOD_COLORS = {
    "random": "#257de0",
    "stratified": "#f47230",
    "balanced": "#00b894",
    "balanced_unweighted": "#8c8c8c",
}


def draw_subsample(
    train: pd.DataFrame, fraction: float, method: str, seed: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a subsample of `train` and a per-row sampling weight (1 unless reweighted)."""
    rng = np.random.default_rng(seed)
    n = round(fraction * len(train))
    is_claim = train["ClaimNb"].to_numpy() > 0
    claim_idx, zero_idx = np.flatnonzero(is_claim), np.flatnonzero(~is_claim)

    if method == "random":
        idx = rng.choice(len(train), size=n, replace=False)
        return train.iloc[idx], np.ones(n)

    if method == "stratified":
        n_c = round(n * len(claim_idx) / len(train))
        idx = np.concatenate(
            [
                rng.choice(claim_idx, size=n_c, replace=False),
                rng.choice(zero_idx, size=n - n_c, replace=False),
            ]
        )
        return train.iloc[idx], np.ones(n)

    if method in ("balanced", "balanced_unweighted"):
        n_c = round(n * BALANCED_CLAIM_SHARE)
        n_0 = n - n_c
        # Oversampling: draw with replacement only when we need more claim rows than exist.
        claims = rng.choice(claim_idx, size=n_c, replace=n_c > len(claim_idx))
        zeros = rng.choice(zero_idx, size=n_0, replace=n_0 > len(zero_idx))
        idx = np.concatenate([claims, zeros])
        if method == "balanced_unweighted":
            return train.iloc[idx], np.ones(n)
        weights = np.concatenate(
            [np.full(n_c, len(claim_idx) / n_c), np.full(n_0, len(zero_idx) / n_0)]
        )
        return train.iloc[idx], weights / weights.mean()

    raise ValueError(f"unknown method {method!r}")


def split_by_policy(sub: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """80/20 positions split where every copy of a policy lands on the same side.

    Oversampling duplicates claim policies; if one copy were in the fit part and another in the
    validation part, the validation score would reward memorisation and early stopping would
    never trigger. Without duplicates this is exactly a plain random 80/20 split of rows.
    """
    ids = sub.index.to_numpy()
    unique_ids = pd.unique(ids)
    _, val_ids = train_test_split(unique_ids, test_size=0.2, random_state=seed)
    in_val = np.isin(ids, val_ids)
    return np.flatnonzero(~in_val), np.flatnonzero(in_val)


def fit_subsample(
    sub: pd.DataFrame, weights: np.ndarray, params: dict, seed: int, max_rounds: int = MAX_ROUNDS
) -> tuple[lgb.LGBMRegressor, float, float]:
    """Fit tuned LightGBM on a subsample with early stopping on 20% of it.

    Returns the model, the training seconds (split + fit + early stopping: the full cost) and a
    recalibration factor: weighted observed / weighted predicted claims on the held-out 20%.
    Multiplying predictions by it fixes the overall level using data the trees did not see.
    """
    params = {k: v for k, v in params.items() if k != "n_estimators"}
    start = time.perf_counter()
    w = sub["Exposure"].to_numpy() * weights
    fit_pos, val_pos = split_by_policy(sub, seed)
    fit, val = sub.iloc[fit_pos], sub.iloc[val_pos]
    model = lgb.LGBMRegressor(
        n_estimators=max_rounds, **{**lgbm_base_params(), "random_state": seed}, **params
    )
    model.fit(
        to_tree_frame(fit),
        fit["Frequency"],
        sample_weight=w[fit_pos],
        eval_X=to_tree_frame(val),
        eval_y=val["Frequency"],
        eval_sample_weight=[w[val_pos]],
        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
    )
    val_pred = model.predict(to_tree_frame(val))
    # Sampling weights only: exposure enters through predicted claims = Exposure * frequency.
    sw = weights[val_pos]
    factor = float(np.sum(sw * val["ClaimNb"]) / np.sum(sw * val["Exposure"] * val_pred))
    return model, time.perf_counter() - start, factor


def run_experiment(
    train: pd.DataFrame,
    test: pd.DataFrame,
    params: dict,
    fractions: list[float],
    methods: list[str],
    seeds: list[int],
    max_rounds: int = MAX_ROUNDS,
) -> pd.DataFrame:
    """One row per (fraction, method, seed): test deviance, Gini, claims ratio, time, trees."""
    x_test = to_tree_frame(test)
    rows = []
    for fraction in fractions:
        for method in methods:
            for seed in seeds:
                sub, weights = draw_subsample(train, fraction, method, seed)
                model, seconds, factor = fit_subsample(sub, weights, params, seed, max_rounds)
                raw = model.predict(x_test)
                pred = raw * factor
                row = {
                    "fraction": fraction,
                    "method": method,
                    "seed": seed,
                    "n_rows": len(sub),
                    "n_claim_rows": int((sub["ClaimNb"] > 0).sum()),
                    "n_trees": int(model.best_iteration_ or max_rounds),
                    "train_seconds": seconds,
                    "test_deviance": poisson_deviance(test["Frequency"], pred, test["Exposure"]),
                    "test_gini": gini(test["ClaimNb"], pred, test["Exposure"]),
                    "claims_ratio": total_claims_ratio(test["ClaimNb"], pred, test["Exposure"]),
                    "recal_factor": factor,
                    "test_deviance_raw": poisson_deviance(test["Frequency"], raw, test["Exposure"]),
                    "claims_ratio_raw": total_claims_ratio(test["ClaimNb"], raw, test["Exposure"]),
                }
                rows.append(row)
                print(
                    f"{fraction:>5.0%} {method:<20} seed {seed}  {seconds:6.1f}s  "
                    f"trees {row['n_trees']:>4}  dev {row['test_deviance']:.4f}  "
                    f"gini {row['test_gini']:.4f}  ratio {row['claims_ratio']:.3f} "
                    f"(raw {row['claims_ratio_raw']:.3f})",
                    flush=True,
                )
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation across seeds for each (fraction, method)."""
    metrics = [
        "train_seconds",
        "n_trees",
        "test_deviance",
        "test_gini",
        "claims_ratio",
        "test_deviance_raw",
        "claims_ratio_raw",
    ]
    g = runs.groupby(["fraction", "method"], sort=False)[metrics].agg(["mean", "std"])
    g.columns = [f"{m}_{s}" for m, s in g.columns]
    g.insert(0, "n_rows", runs.groupby(["fraction", "method"], sort=False)["n_rows"].first())
    return g


def plot_tradeoff(
    summary: pd.DataFrame, references: dict[str, tuple[float, float]], path: str
) -> None:
    """Gini and deviance against training time (log scale), error bars = 1 SD across seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, label in [
        (axes[0], "test_gini", "Test Gini (higher is better)"),
        (axes[1], "test_deviance", "Test Poisson deviance (lower is better)"),
    ]:
        for i, (name, (dev, g)) in enumerate(references.items()):
            ax.axhline(
                g if metric == "test_gini" else dev,
                color="#8c8c8c",
                lw=1.2,
                ls=["--", ":"][i % 2],
                label=f"{name}, 100% data",
            )
        for method, color in METHOD_COLORS.items():
            if method not in summary.index.get_level_values("method"):
                continue
            s = summary.xs(method, level="method")
            ax.errorbar(
                s["train_seconds_mean"],
                s[f"{metric}_mean"],
                xerr=s["train_seconds_std"],
                yerr=s[f"{metric}_std"],
                color=color,
                lw=2,
                marker="o",
                ms=6,
                capsize=3,
                label=method.replace("_", " "),
            )
        if "random" in summary.index.get_level_values("method"):
            s = summary.xs("random", level="method")
            for frac, r in s.iterrows():
                ax.annotate(
                    f"{frac:.0%}",
                    (r["train_seconds_mean"], r[f"{metric}_mean"]),
                    textcoords="offset points",
                    xytext=(6, -12 if metric == "test_gini" else 6),
                    fontsize=9,
                    color="#666666",
                )
        ax.set_xscale("log")
        ax.set_xlabel("Training time, seconds (log scale; labels = training fraction)")
        ax.set_ylabel(label)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors="#666666")
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle(
        "Subsampling: test performance vs training time (mean ± 1 SD over 5 seeds)",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run the grid, save per-run and summary tables and the trade-off figure."""
    parser = argparse.ArgumentParser(description="Subsampling experiment")
    parser.add_argument("--fractions", type=float, nargs="+", default=FRACTIONS)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()

    train, test = load_clean_split()
    runs = run_experiment(train, test, load_params(), args.fractions, args.methods, args.seeds)
    summary = summarise(runs)
    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    runs.round(6).to_csv(REPORTS / "subsampling_runs.csv", index=False)
    summary.round(6).to_csv(REPORTS / "subsampling_summary.csv")

    results = pd.read_csv(REPORTS / "results.csv", index_col="model")
    refs = {
        m: (results.loc[m, "test_deviance"], results.loc[m, "test_gini"])
        for m in ["LightGBM (tuned)", "Poisson GLM"]
        if m in results.index
    }
    plot_tradeoff(summary, refs, FIGURES / "subsampling_tradeoff.png")
    cols = [
        "n_rows",
        "train_seconds_mean",
        "n_trees_mean",
        "test_deviance_mean",
        "test_deviance_std",
        "test_gini_mean",
        "test_gini_std",
        "claims_ratio_mean",
        "claims_ratio_raw_mean",
        "test_deviance_raw_mean",
    ]
    print(summary[cols].round(4).to_string())
    print(f"Saved {REPORTS / 'subsampling_summary.csv'} and {FIGURES / 'subsampling_tradeoff.png'}")


if __name__ == "__main__":
    main()
