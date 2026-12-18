"""Evaluation of claim-frequency models: deviance, Lorenz curve + Gini, calibration by decile.

Run: uv run python -m claims_freq.evaluate     (refits all models, ~1-2 minutes)

Accuracy is meaningless here (95% of policies have zero claims, so "predict zero" is 95%
accurate). We ask three different questions instead:
- Deviance: how close are the predicted frequencies to what happened? (overall fit)
- Gini:     does the model put the risky policies at the top? (ranking / segmentation)
- Calibration by decile: within each risk band, is the predicted level right? (pricing level)
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_poisson_deviance

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# Colours: fixed categorical order (validated palette), gray for reference lines.
COLORS = {
    "Poisson GLM": "#257de0",
    "HistGradientBoosting": "#f47230",
    "LightGBM (tuned)": "#00b894",
}
REFERENCE = "#8c8c8c"
TEXT_2 = "#666666"


# --------------------------------------------------------------------------- deviance
def poisson_deviance(y_freq: np.ndarray, pred_freq: np.ndarray, exposure: np.ndarray) -> float:
    """Exposure-weighted mean Poisson deviance of predicted vs observed frequency (lower is better).

    Each policy's deviance 2*[y*log(y/mu) - (y - mu)] is weighted by its exposure, so a policy
    observed for a full year counts four times as much as one observed for three months.
    """
    return float(mean_poisson_deviance(y_freq, pred_freq, sample_weight=exposure))


def unit_poisson_deviance(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Per-policy Poisson deviance 2*[y*log(y/mu) - y + mu], with 0*log(0) = 0."""
    y, mu = np.asarray(y, dtype=float), np.asarray(mu, dtype=float)
    ylogy = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    return 2.0 * (ylogy - y + mu)


def deviance_explained(dev_model: float, dev_null: float) -> float:
    """Share of the constant model's deviance removed by the model (a pseudo R², 'D²')."""
    return 1.0 - dev_model / dev_null


def total_claims_ratio(claims: np.ndarray, pred_freq: np.ndarray, exposure: np.ndarray) -> float:
    """Predicted total claims / observed total claims. 1.0 means the portfolio total is right."""
    return float(np.sum(pred_freq * exposure) / np.sum(claims))


# --------------------------------------------------------------------------- ranking
def lorenz_curve(
    claims: np.ndarray, pred_freq: np.ndarray, exposure: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative share of exposure (x) vs cumulative share of claims (y), safest policies first.

    A model that ranks well puts few claims among its 'safest' policies, so its curve sags far
    below the diagonal. A model that ranks at random follows the diagonal.
    """
    order = np.argsort(np.asarray(pred_freq), kind="stable")
    cum_exp = np.cumsum(np.asarray(exposure, dtype=float)[order])
    cum_claims = np.cumsum(np.asarray(claims, dtype=float)[order])
    x = np.concatenate([[0.0], cum_exp / cum_exp[-1]])
    y = np.concatenate([[0.0], cum_claims / cum_claims[-1]])
    return x, y


def gini(claims: np.ndarray, pred_freq: np.ndarray, exposure: np.ndarray) -> float:
    """Gini = 1 - 2 * (area under the Lorenz curve). 0 = random ranking, higher = better."""
    x, y = lorenz_curve(claims, pred_freq, exposure)
    return float(1.0 - 2.0 * np.trapezoid(y, x))


# --------------------------------------------------------------------------- calibration
def calibration_table(
    claims: np.ndarray, pred_freq: np.ndarray, exposure: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    """Group policies into bins of equal exposure by predicted frequency; compare levels.

    For each bin: predicted claims = sum(pred * exposure), observed claims = sum(ClaimNb).
    Also returns an approximate 95% Poisson interval for the observed frequency.
    """
    pred_freq = np.asarray(pred_freq, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    order = np.argsort(pred_freq, kind="stable")
    cum = np.cumsum(exposure[order]) / exposure.sum()
    bins = np.empty(len(order), dtype=int)
    bins[order] = np.minimum((cum * n_bins).astype(int), n_bins - 1) + 1
    df = pd.DataFrame(
        {"bin": bins, "exposure": exposure, "obs": claims, "pred": pred_freq * exposure}
    )
    t = df.groupby("bin").agg(
        exposure=("exposure", "sum"),
        observed_claims=("obs", "sum"),
        predicted_claims=("pred", "sum"),
    )
    t["observed_freq"] = t["observed_claims"] / t["exposure"]
    t["predicted_freq"] = t["predicted_claims"] / t["exposure"]
    t["obs_over_pred"] = t["observed_claims"] / t["predicted_claims"]
    half_width = 1.96 * np.sqrt(t["observed_claims"]) / t["exposure"]
    t["observed_lo"] = t["observed_freq"] - half_width
    t["observed_hi"] = t["observed_freq"] + half_width
    return t


# --------------------------------------------------------------------------- uncertainty
def bootstrap_metrics(
    claims: np.ndarray,
    exposure: np.ndarray,
    preds: dict[str, np.ndarray],
    baseline: str,
    n_boot: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Bootstrap the test set to get 95% intervals for deviance, Gini and the gain over `baseline`.

    Every model is scored on the same resample each time (a paired bootstrap), so the interval
    for the *difference* is much tighter than the two separate intervals would suggest.
    """
    claims = np.asarray(claims, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    y = claims / exposure
    rng = np.random.default_rng(seed)
    n = len(claims)
    counts = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]
    unit = {m: unit_poisson_deviance(y, p) for m, p in preds.items()}
    order = {m: np.argsort(p, kind="stable") for m, p in preds.items()}

    def dev(m: str, c: np.ndarray) -> float:
        w = c * exposure
        return float(np.sum(w * unit[m]) / np.sum(w))

    def boot_gini(m: str, c: np.ndarray) -> float:
        o = order[m]
        cx = np.concatenate([[0.0], np.cumsum((c * exposure)[o])])
        cy = np.concatenate([[0.0], np.cumsum((c * claims)[o])])
        return float(1.0 - 2.0 * np.trapezoid(cy / cy[-1], cx / cx[-1]))

    rows = []
    for m in preds:
        devs = np.array([dev(m, c) for c in counts])
        gains = np.array([dev(baseline, c) for c in counts]) - devs
        ginis = np.array([boot_gini(m, c) for c in counts])
        rows.append(
            {
                "model": m,
                "test_deviance_lo": np.percentile(devs, 2.5),
                "test_deviance_hi": np.percentile(devs, 97.5),
                f"deviance_gain_vs_{baseline}_lo": np.percentile(gains, 2.5),
                f"deviance_gain_vs_{baseline}_hi": np.percentile(gains, 97.5),
                "gini_lo": np.percentile(ginis, 2.5),
                "gini_hi": np.percentile(ginis, 97.5),
            }
        )
    return pd.DataFrame(rows).set_index("model")


# --------------------------------------------------------------------------- figures
def plot_lorenz(test: pd.DataFrame, preds: dict[str, np.ndarray], path: Path) -> None:
    """Lorenz curves of each model, plus the random (diagonal) and oracle references."""
    claims, exposure = test["ClaimNb"].to_numpy(), test["Exposure"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], color=REFERENCE, lw=1.5, ls="--", label="Random ranking (Gini 0)")
    x, y = lorenz_curve(claims, test["Frequency"].to_numpy(), exposure)
    g = gini(claims, test["Frequency"].to_numpy(), exposure)
    ax.plot(x, y, color=REFERENCE, lw=1.5, ls=":", label=f"Oracle: actual frequency ({g:.3f})")
    for name, color in COLORS.items():
        x, y = lorenz_curve(claims, preds[name], exposure)
        ax.plot(
            x, y, color=color, lw=2, label=f"{name} ({gini(claims, preds[name], exposure):.3f})"
        )
    ax.set_xlabel("Cumulative share of exposure (policies ordered safest → riskiest)")
    ax.set_ylabel("Cumulative share of claims")
    ax.set_title("Lorenz curves on the test set (Gini in brackets)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(tables: dict[str, pd.DataFrame], path: Path) -> None:
    """One panel per model: predicted vs observed frequency in each predicted-risk decile."""
    fig, axes = plt.subplots(1, len(tables), figsize=(5 * len(tables), 4.5), sharey=True)
    for ax, (name, t) in zip(np.atleast_1d(axes), tables.items(), strict=True):
        color = COLORS[name]
        ax.plot(
            t.index, t["predicted_freq"], color=color, lw=2, marker="o", ms=5, label="Predicted"
        )
        ax.errorbar(
            t.index,
            t["observed_freq"],
            yerr=[t["observed_freq"] - t["observed_lo"], t["observed_hi"] - t["observed_freq"]],
            fmt="s",
            ms=6,
            color="#191919",
            mfc="white",
            capsize=3,
            lw=1,
            label="Observed (95% interval)",
        )
        ax.set_title(name, loc="left")
        ax.set_xlabel("Predicted-risk decile (equal exposure)")
        ax.set_xticks(t.index)
        _style(ax)
    axes[0].set_ylabel("Claim frequency (claims per policy-year)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle(
        "Calibration on the test set: predicted vs observed by risk decile", x=0.01, ha="left"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _style(ax: plt.Axes) -> None:
    """Recessive axes: no top/right spines, light grid, secondary-coloured ticks."""
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_2)


# --------------------------------------------------------------------------- report
def results_table(results: list, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """The project's comparison table: one row per model, all metrics on the fixed test set."""
    from claims_freq.features import RAW_FEATURES

    claims, exposure, y = test["ClaimNb"], test["Exposure"], test["Frequency"]
    preds = {r.name: r.model.predict(test[RAW_FEATURES]) for r in results}
    null_name = results[0].name
    null_dev = poisson_deviance(y, preds[null_name], exposure)
    rows = []
    for r in results:
        p = preds[r.name]
        cal = calibration_table(claims, p, exposure)
        dev = poisson_deviance(y, p, exposure)
        train_pred = r.model.predict(train[RAW_FEATURES])
        rows.append(
            {
                "model": r.name,
                "train_deviance": poisson_deviance(
                    train["Frequency"], train_pred, train["Exposure"]
                ),
                "test_deviance": dev,
                "test_D2": deviance_explained(dev, null_dev),
                "test_gini": gini(claims, p, exposure),
                "claims_ratio": total_claims_ratio(claims, p, exposure),
                "top_decile_obs_over_pred": cal["obs_over_pred"].iloc[-1],
                "max_decile_error": float((cal["obs_over_pred"] - 1).abs().max()),
                "train_seconds": r.train_seconds,
            }
        )
    return pd.DataFrame(rows).set_index("model")


def main() -> None:
    """Refit all models on the fixed split, compute every metric, save table and figures."""
    from claims_freq.data import load_clean_split
    from claims_freq.features import RAW_FEATURES
    from claims_freq.gbm import fit_hgb, fit_lgbm, load_params
    from claims_freq.model import fit_dummy, fit_glm

    train, test = load_clean_split()
    results = [
        fit_dummy(train),
        fit_glm(train),
        fit_hgb(train),
        fit_lgbm(train, load_params()),
    ]
    table = results_table(results, train, test)
    preds = {r.name: r.model.predict(test[RAW_FEATURES]) for r in results}
    boot = bootstrap_metrics(
        test["ClaimNb"], test["Exposure"], {k: preds[k] for k in COLORS}, baseline="Poisson GLM"
    )
    table = table.join(boot)
    oracle = gini(test["ClaimNb"], test["Frequency"], test["Exposure"])

    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(REPORTS / "results.csv")
    tables = {
        name: calibration_table(test["ClaimNb"], preds[name], test["Exposure"]) for name in COLORS
    }
    pd.concat(tables, names=["model"]).round(6).to_csv(REPORTS / "calibration_by_decile.csv")
    plot_lorenz(test, preds, FIGURES / "lorenz_curves.png")
    plot_calibration(tables, FIGURES / "calibration_deciles.png")

    pd.set_option("display.width", 200)
    main_cols = [c for c in table.columns if not c.endswith(("_lo", "_hi"))]
    print(table[main_cols].round(4).to_string())
    print("\n95% paired-bootstrap intervals (200 resamples of the test set):")
    print(
        table[[c for c in table.columns if c.endswith(("_lo", "_hi"))]]
        .dropna()
        .round(4)
        .to_string()
    )
    print(f"\nOracle Gini (ranking by the actual observed frequency): {oracle:.4f}")
    for name, t in tables.items():
        print(f"\nCalibration by decile: {name}")
        print(
            t[["exposure", "predicted_claims", "observed_claims", "obs_over_pred"]]
            .round(3)
            .to_string()
        )
    print(f"\nSaved {REPORTS / 'results.csv'} and figures in {FIGURES}")


if __name__ == "__main__":
    main()
