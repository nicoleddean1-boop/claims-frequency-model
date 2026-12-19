"""Phase 6: what did the models learn?

Run: uv run python -m claims_freq.interpret     (~1 minute)

- SHAP values: for each policy, how much each feature pushes its predicted log-frequency up
  or down from the portfolio average. They add up exactly to the prediction (on the log scale),
  which makes them the tree-model analogue of a GLM's coefficient x feature value.
  We take exact TreeSHAP values from LightGBM itself (`pred_contrib=True`).
- Partial dependence: the average prediction when one feature is set to a value for every
  policy. For the GLM this is exactly its relativity curve, so the two models can be compared
  on the same axis.
- Interactions: SHAP's interaction ranking measures how much one feature's effect changes with
  the value of another. A GLM without interaction terms cannot express these at all.
"""

import matplotlib
import numpy as np
import pandas as pd
import shap

from claims_freq.data import load_clean_split
from claims_freq.evaluate import FIGURES, REPORTS
from claims_freq.features import RAW_FEATURES
from claims_freq.gbm import CATEGORIES, TreeModel, fit_lgbm, load_params, to_tree_frame
from claims_freq.model import fit_glm, glm_relativities

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 0
GLM_COLOR, GBM_COLOR = "#257de0", "#00b894"


def shap_values(model: TreeModel, df: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Exact TreeSHAP values (log-frequency scale) and the base value, from LightGBM itself."""
    contrib = model.model.predict(to_tree_frame(df, model.features), pred_contrib=True)
    return contrib[:, :-1], float(contrib[0, -1])


def numeric_view(df: pd.DataFrame) -> pd.DataFrame:
    """Features as numbers for plotting: categories become their level index."""
    x = to_tree_frame(df)
    for col in CATEGORIES:
        x[col] = x[col].cat.codes.astype(float)
    return x


def shap_importance(values: np.ndarray, features: list[str]) -> pd.Series:
    """Mean |SHAP| per feature: average size of its push on log-frequency."""
    return pd.Series(np.abs(values).mean(axis=0), index=features).sort_values(ascending=False)


def top_interactions(values: np.ndarray, x: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    """For each feature, the partner that best explains the spread in its SHAP values."""
    rows = []
    for i, feat in enumerate(x.columns):
        scores = _interaction_scores(i, values, x.to_numpy())
        for j in np.argsort(-scores)[:2]:
            rows.append({"feature": feat, "partner": x.columns[j], "strength": scores[j]})
    out = pd.DataFrame(rows).sort_values("strength", ascending=False)
    return out.head(n).reset_index(drop=True)


def _interaction_scores(i: int, values: np.ndarray, x: np.ndarray, bins: int = 50) -> np.ndarray:
    """Approximate interaction score (the statistic shap uses to colour dependence plots).

    Policies are sorted by feature i and cut into 50 bins. Within a bin feature i is roughly
    constant, so any remaining spread in its SHAP value must come from other features. We sum,
    over bins, |corr(SHAP_i, feature j)|. Range 0 (no interaction) to 50 (in every bin).
    """
    order = np.argsort(x[:, i])
    chunks = np.array_split(order, bins)
    scores = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        if j == i:
            continue
        for c in chunks:
            a, b = values[c, i], x[c, j]
            if np.std(a) > 0 and np.nanstd(b) > 0:
                ok = ~np.isnan(b)
                if ok.sum() > 2:
                    scores[j] += abs(np.corrcoef(a[ok], b[ok])[0, 1])
    return scores


def partial_dependence(model, df: pd.DataFrame, feature: str, grid: list) -> pd.Series:
    """Average predicted frequency over `df` with `feature` set to each grid value."""
    out = {}
    for value in grid:
        x = df.copy()
        x[feature] = value
        out[value] = float(np.mean(model.predict(x)))
    return pd.Series(out, name=feature)


def pd_grid(df: pd.DataFrame, feature: str) -> list:
    """Grid for partial dependence: levels for categoricals, distinct values or quantiles else."""
    if feature in CATEGORIES:
        return CATEGORIES[feature]
    values = df[feature]
    if values.nunique() <= 40:
        return sorted(values.unique().tolist())
    return sorted(set(np.quantile(values, np.linspace(0.01, 0.99, 30)).round().astype(int)))


def plot_pd(pds: dict[str, tuple[pd.Series, pd.Series]], path) -> None:
    """GLM vs LightGBM partial dependence, each relative to its own average (1.0 = average)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (feat, (glm, gbm)) in zip(axes.flat, pds.items(), strict=False):
        categorical = feat in CATEGORIES
        xs = np.arange(len(glm)) if categorical else glm.index
        ax.axhline(1, color="#8c8c8c", lw=1, ls="--")
        ax.plot(xs, glm / glm.mean(), color=GLM_COLOR, lw=2, marker="o", ms=4, label="Poisson GLM")
        ax.plot(xs, gbm / gbm.mean(), color=GBM_COLOR, lw=2, marker="o", ms=4, label="LightGBM")
        if categorical:
            ax.set_xticks(xs, glm.index, rotation=90 if len(xs) > 8 else 0, fontsize=8)
        ax.set_title(feat, loc="left")
        ax.set_ylabel("Relative frequency (1 = average)")
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.grid(color="#e6e6e6", lw=0.8)
    axes.flat[0].legend(frameon=False)
    fig.suptitle("Partial dependence: GLM relativities vs LightGBM", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dependence(values: np.ndarray, x: pd.DataFrame, pairs: list[tuple[str, str]], path):
    """SHAP dependence plots: feature value vs its SHAP value, coloured by its partner."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(6 * len(pairs), 4.8))
    for ax, (feat, partner) in zip(np.atleast_1d(axes), pairs, strict=True):
        shap.dependence_plot(
            feat, values, x, interaction_index=partner, ax=ax, show=False, alpha=0.6, dot_size=8
        )
        ax.set_title(f"{feat}, coloured by {partner}", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Fit GLM + LightGBM; save SHAP, interaction, partial-dependence and relativity outputs."""
    train, test = load_clean_split()
    glm = fit_glm(train).model
    gbm = fit_lgbm(train, load_params()).model
    FIGURES.mkdir(parents=True, exist_ok=True)

    sample = test.sample(5000, random_state=SEED)
    values, base = shap_values(gbm, sample)
    x = numeric_view(sample)
    imp = shap_importance(values, RAW_FEATURES)
    imp.round(4).to_csv(REPORTS / "shap_importance.csv", header=["mean_abs_shap"])
    print(f"SHAP base value: log-frequency {base:.3f} = frequency {np.exp(base):.4f}")
    print("Mean |SHAP| (log scale):\n" + imp.round(4).to_string())

    shap.summary_plot(values, x, show=False, max_display=9, plot_size=(8, 5))
    plt.title("LightGBM SHAP values (log-frequency), 5,000 test policies", loc="left")
    plt.tight_layout()
    plt.savefig(FIGURES / "shap_summary.png", dpi=150)
    plt.close("all")

    inter = top_interactions(values, x)
    inter.round(3).to_csv(REPORTS / "shap_interactions.csv", index=False)
    print(
        "\nStrongest interactions (SHAP spread explained by partner):\n"
        + inter.round(2).to_string()
    )
    pairs, seen = [], set()
    for _, r in inter.iterrows():
        key = frozenset([r["feature"], r["partner"]])
        if key not in seen and len(pairs) < 3:
            pairs.append((r["feature"], r["partner"]))
            seen.add(key)
    plot_dependence(values, x, pairs, FIGURES / "shap_dependence.png")

    pd_sample = train.sample(3000, random_state=SEED)
    pds = {}
    for feat in imp.index[:4]:
        grid = pd_grid(train, feat)
        pds[feat] = (
            partial_dependence(glm, pd_sample, feat, grid),
            partial_dependence(gbm, pd_sample, feat, grid),
        )
    plot_pd(pds, FIGURES / "pdp_glm_vs_lgbm.png")
    pd.concat(
        {f: pd.DataFrame({"glm": g, "lgbm": b}) for f, (g, b) in pds.items()}, names=["feature"]
    ).round(5).to_csv(REPORTS / "partial_dependence.csv")

    rel = glm_relativities(glm)
    rel.round(4).to_csv(REPORTS / "glm_relativities.csv")
    print("\nGLM relativities, top 10 by distance from 1:")
    print(rel.iloc[np.argsort(-np.abs(np.log(rel.to_numpy())))].head(10).round(3).to_string())
    print(f"\nSaved figures shap_summary, shap_dependence, pdp_glm_vs_lgbm in {FIGURES}")


if __name__ == "__main__":
    main()
