"""Exploratory analysis for claim frequency. Run: uv run python -m claims_freq.eda"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from claims_freq.data import clean, load_raw  # noqa: E402

FIG = Path(__file__).resolve().parents[2] / "reports" / "figures"


def freq_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Exposure-weighted frequency per level: sum(claims) / sum(exposure)."""
    g = df.groupby(col, observed=True).agg(claims=("ClaimNb", "sum"), exposure=("Exposure", "sum"))
    g["frequency"] = g["claims"] / g["exposure"]
    g["share_of_exposure"] = g["exposure"] / g["exposure"].sum()
    return g


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    df = clean(raw)
    df["VehGas"] = df["VehGas"].str.strip("'")

    print("Rows:", len(df))
    print("\nClaimNb before capping:\n", raw["ClaimNb"].value_counts().sort_index())
    print("\nShare with zero claims: {:.2%}".format((df["ClaimNb"] == 0).mean()))
    print("\nExposure:\n", raw["Exposure"].describe().round(3))
    print("Policies with exposure > 1 (capped):", (raw["Exposure"] > 1).sum())
    overall = df["ClaimNb"].sum() / df["Exposure"].sum()
    print(f"\nPortfolio frequency (claims per policy-year): {overall:.4f}")
    print("Naive mean of ClaimNb/Exposure (WRONG way): {:.4f}".format(df["Frequency"].mean()))

    df["DrivAgeBand"] = pd.cut(df["DrivAge"], [17, 21, 25, 30, 40, 50, 60, 70, 100])
    df["BMBand"] = pd.cut(df["BonusMalus"], [49, 50, 60, 70, 80, 100, 230])
    df["DensityDecile"] = pd.qcut(np.log(df["Density"]), 10, labels=False) + 1
    df["VehPowerCap"] = df["VehPower"].clip(upper=12)

    factors = ["DrivAgeBand", "BMBand", "VehPowerCap", "Area", "DensityDecile", "VehGas"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.flat, factors, strict=False):
        t = freq_by(df, col)
        print(f"\nFrequency by {col}:\n", t.round(4))
        ax.bar(t.index.astype(str), t["frequency"], color="#3b6ea5")
        ax.axhline(overall, color="grey", ls="--", lw=1)
        ax.set_title(f"Claim frequency by {col}")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIG / "frequency_by_factor.png", dpi=120)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(raw["Exposure"].clip(upper=1), bins=50, color="#3b6ea5")
    ax[0].set_title("Exposure (policy-years)")
    df["ClaimNb"].value_counts().sort_index().plot.bar(ax=ax[1], logy=True, color="#3b6ea5")
    ax[1].set_title("Claims per policy (log scale)")
    fig.tight_layout()
    fig.savefig(FIG / "exposure_and_claims.png", dpi=120)


if __name__ == "__main__":
    main()
