"""Shared test fixtures: a small synthetic policy table, so tests never download the real data."""

import numpy as np
import pandas as pd
import pytest

from claims_freq.data import clean


@pytest.fixture(scope="session")
def policies() -> pd.DataFrame:
    """5,000 fake policies whose true frequency rises with BonusMalus and young driver age."""
    rng = np.random.default_rng(0)
    n = 5_000
    df = pd.DataFrame(
        {
            "Area": rng.choice(list("ABCDEF"), n),
            "VehPower": rng.integers(4, 16, n),
            "VehAge": rng.integers(0, 25, n),
            "DrivAge": rng.integers(18, 90, n),
            "BonusMalus": rng.choice([50, 50, 50, 60, 80, 100, 150, 200], n),
            "VehBrand": rng.choice(["B1", "B2", "B12"], n),
            "VehGas": rng.choice(["'Regular'", "'Diesel'"], n),
            "Density": rng.integers(2, 27_000, n),
            "Region": rng.choice(["R11", "R24", "R82"], n),
            "Exposure": rng.uniform(0.05, 1.0, n),
        }
    )
    true_freq = 0.05 * np.exp(0.015 * (df["BonusMalus"] - 50) + 0.6 * (df["DrivAge"] < 25))
    df["ClaimNb"] = rng.poisson(true_freq * df["Exposure"])
    return clean(df)
