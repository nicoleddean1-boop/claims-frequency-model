"""Phase 7: fairness ablation and proxy analysis.

Run: uv run python -m claims_freq.fairness     (~2 minutes)

Question: how much of the models' performance rests on where the policyholder lives?
Geography is legal to use in French motor pricing, but it can stand in for characteristics
that are not (ethnic origin, for instance, is correlated with region and urban density).
We retrain both models without Region, then without every geographic feature (Region, Area,
Density), and measure the change on the same test set. We also measure how strongly the
geographic features encode each other: if dropping Region costs little because Density and
Area carry the same information, removing Region alone does not remove the geography.
"""

import numpy as np
import pandas as pd

from claims_freq.data import load_clean_split
from claims_freq.evaluate import REPORTS, gini, poisson_deviance, total_claims_ratio
from claims_freq.features import RAW_FEATURES
from claims_freq.gbm import fit_lgbm, load_params
from claims_freq.model import fit_glm

VARIANTS: dict[str, tuple[str, ...]] = {
    "all features": (),
    "without Region": ("Region",),
    "without Region, Area, Density": ("Region", "Area", "Density"),
}


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Association between two categorical variables, 0 (none) to 1 (one determines the other)."""
    table = pd.crosstab(a, b).to_numpy().astype(float)
    n = table.sum()
    expected = table.sum(1, keepdims=True) @ table.sum(0, keepdims=True) / n
    chi2 = np.sum((table - expected) ** 2 / expected)
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k)))


def proxy_table(df: pd.DataFrame) -> pd.DataFrame:
    """Cramér's V between Region, Area and Density deciles."""
    cols = {
        "Region": df["Region"].astype(str),
        "Area": df["Area"].astype(str),
        "Density decile": pd.qcut(df["Density"].rank(method="first"), 10, labels=False),
    }
    pairs = [("Area", "Density decile"), ("Region", "Area"), ("Region", "Density decile")]
    return pd.DataFrame(
        [{"pair": f"{a} vs {b}", "cramers_v": cramers_v(cols[a], cols[b])} for a, b in pairs]
    )


def ablation(train: pd.DataFrame, test: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Refit GLM and LightGBM for each feature set; score on the fixed test set."""
    rows = []
    for variant, drop in VARIANTS.items():
        features = [f for f in RAW_FEATURES if f not in drop]
        for result in [
            fit_glm(train, drop=drop, name="Poisson GLM"),
            fit_lgbm(train, params, features=features, name="LightGBM (tuned)"),
        ]:
            pred = result.model.predict(test)
            rows.append(
                {
                    "model": result.name,
                    "variant": variant,
                    "test_deviance": poisson_deviance(test["Frequency"], pred, test["Exposure"]),
                    "test_gini": gini(test["ClaimNb"], pred, test["Exposure"]),
                    "claims_ratio": total_claims_ratio(test["ClaimNb"], pred, test["Exposure"]),
                }
            )
    table = (
        pd.DataFrame(rows).set_index(["model", "variant"]).sort_index(level=0, sort_remaining=False)
    )
    base = table.xs("all features", level="variant")
    table["gini_change"] = (
        table["test_gini"]
        - base["test_gini"].reindex(table.index.get_level_values("model")).to_numpy()
    )
    table["deviance_change"] = (
        table["test_deviance"]
        - base["test_deviance"].reindex(table.index.get_level_values("model")).to_numpy()
    )
    return table


def main() -> None:
    """Run the ablation and proxy analysis, print and save both tables."""
    train, test = load_clean_split()
    proxies = proxy_table(train)
    print("Association between geographic features (Cramér's V):")
    print(proxies.round(3).to_string(index=False))
    table = ablation(train, test, load_params())
    print("\nAblation on the fixed test set:")
    print(table.round(4).to_string())
    proxies.round(4).to_csv(REPORTS / "proxy_association.csv", index=False)
    table.round(6).to_csv(REPORTS / "fairness_ablation.csv")
    print(f"\nSaved {REPORTS / 'fairness_ablation.csv'}")


if __name__ == "__main__":
    main()
