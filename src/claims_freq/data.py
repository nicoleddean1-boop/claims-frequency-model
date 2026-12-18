"""Load the French Motor TPL frequency dataset (freMTPL2freq, OpenML id 41214)."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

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
    if "VehGas" in df:
        # OpenML stores the values with literal quotes: "'Regular'" -> "Regular".
        df["VehGas"] = df["VehGas"].astype(str).str.strip("'")
    return df


def split(
    df: pd.DataFrame, test_size: float = 0.25, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The project's one fixed train/test split (random, by policy)."""
    train, test = train_test_split(df, test_size=test_size, random_state=seed)
    return train, test


def load_clean_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, clean and split the full dataset: the starting point of every model script."""
    return split(clean(load_raw()))
