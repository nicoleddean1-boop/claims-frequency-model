"""Feature engineering for the Poisson GLM.

A GLM is linear in its inputs (on the log scale), so we hand it features it can use linearly:
- categorical columns become one-hot indicator columns (one 0/1 column per level);
- driver age and vehicle age are cut into bands, because their effect is U-shaped or
  step-like, not a straight line;
- population density is heavily skewed (2 to 27,000 people per km²), so we take its log;
- vehicle power and bonus-malus are capped so a handful of extreme values do not drive the fit.

All of this lives inside one scikit-learn pipeline, so the exact same steps run at training
time, at test time and later inside the API.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Raw columns a policy must provide to be scored.
RAW_FEATURES = [
    "Area",
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "VehBrand",
    "VehGas",
    "Density",
    "Region",
]

DRIV_AGE_BINS = [17, 21, 25, 30, 40, 50, 60, 70, 101]
VEH_AGE_BINS = [-1, 0, 1, 2, 5, 10, 15, 101]
VEH_POWER_CAP = 12
BONUS_MALUS_CAP = 150

CATEGORICAL = ["Area", "VehBrand", "VehGas", "Region", "VehPowerCap", "DrivAgeBand", "VehAgeBand"]
NUMERIC = ["BonusMalusCap", "LogDensity"]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Return the GLM-ready columns (bands, caps, logs) built from the raw features."""
    out = pd.DataFrame(index=df.index)
    for col in ["Area", "VehBrand", "Region"]:
        out[col] = df[col].astype(str)
    out["VehGas"] = df["VehGas"].astype(str).str.strip("'")
    out["VehPowerCap"] = df["VehPower"].clip(upper=VEH_POWER_CAP).astype(str)
    out["DrivAgeBand"] = pd.cut(df["DrivAge"], DRIV_AGE_BINS).astype(str)
    out["VehAgeBand"] = pd.cut(df["VehAge"], VEH_AGE_BINS).astype(str)
    out["BonusMalusCap"] = df["BonusMalus"].clip(upper=BONUS_MALUS_CAP).astype(float)
    out["LogDensity"] = np.log(df["Density"].clip(lower=1)).astype(float)
    return out


# Which GLM design columns come from which raw column (used to drop a raw feature).
DERIVED_FROM = {"VehPower": "VehPowerCap", "DrivAge": "DrivAgeBand", "VehAge": "VehAgeBand",
                "BonusMalus": "BonusMalusCap", "Density": "LogDensity"}  # fmt: skip


def make_glm_preprocessor(drop: tuple[str, ...] = ()) -> Pipeline:
    """Raw policy columns -> numeric design matrix (one-hot categoricals + scaled numerics).

    `drop` lists raw features to leave out (e.g. ("Region",) for the fairness ablation).
    """
    dropped = {DERIVED_FROM.get(c, c) for c in drop}
    categorical = [c for c in CATEGORICAL if c not in dropped]
    numeric = [c for c in NUMERIC if c not in dropped]
    columns = ColumnTransformer(
        [
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ("scale", StandardScaler(), numeric),
        ],
        verbose_feature_names_out=True,
    )
    return make_pipeline(FunctionTransformer(add_derived), columns)
