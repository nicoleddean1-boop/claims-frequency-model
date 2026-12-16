"""Load the French Motor TPL frequency dataset (freMTPL2freq, OpenML id 41214)."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

CACHE = Path(__file__).resolve().parents[2] / "data" / "freMTPL2freq.parquet"


def load_raw(cache: Path = CACHE) -> pd.DataFrame:
    """Download once, then read from a local parquet cache."""
    if cache.exists():
        return pd.read_parquet(cache)
    df = fetch_openml(data_id=41214, as_frame=True).frame
    df["IDpol"] = df["IDpol"].astype(int)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Cap extreme values as in the scikit-learn Poisson example."""
    df = df.copy()
    df["ClaimNb"] = df["ClaimNb"].clip(upper=4)
    df["Exposure"] = df["Exposure"].clip(upper=1)
    df["Frequency"] = df["ClaimNb"] / df["Exposure"]
    return df
