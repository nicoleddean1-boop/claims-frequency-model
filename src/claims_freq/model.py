"""Phase 2: Poisson GLM baseline and constant-mean baseline.

Run: uv run python -m claims_freq.model

Both models predict claim frequency (claims per policy-year). They are trained on the target
ClaimNb / Exposure with sample_weight = Exposure. For a Poisson model this is mathematically
the same as modelling ClaimNb with log(Exposure) as an offset, which is the textbook actuarial
set-up.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline, make_pipeline

from claims_freq.data import load_clean_split
from claims_freq.evaluate import deviance_explained, poisson_deviance, total_claims_ratio
from claims_freq.features import RAW_FEATURES, make_glm_preprocessor

REPORTS = Path(__file__).resolve().parents[2] / "reports"
GLM_ALPHA = 1e-4  # tiny ridge penalty: keeps the one-hot fit stable, barely shrinks anything


class Predictor(Protocol):
    """Anything that maps a raw policy table to predicted frequencies."""

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass
class FitResult:
    """A fitted model plus how long it took to train."""

    name: str
    model: Predictor
    train_seconds: float


def fit_dummy(train: pd.DataFrame) -> FitResult:
    """Constant model: predicts the exposure-weighted portfolio frequency for every policy."""
    start = time.perf_counter()
    model = DummyRegressor(strategy="mean")
    model.fit(train[RAW_FEATURES], train["Frequency"], sample_weight=train["Exposure"])
    return FitResult("Constant mean", model, time.perf_counter() - start)


def make_glm(alpha: float = GLM_ALPHA, drop: tuple[str, ...] = ()) -> Pipeline:
    """Preprocessing + Poisson GLM with log link."""
    glm = PoissonRegressor(alpha=alpha, solver="newton-cholesky", max_iter=300)
    return make_pipeline(make_glm_preprocessor(drop), glm)


def fit_glm(
    train: pd.DataFrame,
    alpha: float = GLM_ALPHA,
    drop: tuple[str, ...] = (),
    name: str = "Poisson GLM",
) -> FitResult:
    """Fit the Poisson GLM on frequency, weighting each policy by its exposure."""
    model = make_glm(alpha, drop)
    start = time.perf_counter()
    model.fit(
        train[RAW_FEATURES],
        train["Frequency"],
        poissonregressor__sample_weight=train["Exposure"],
    )
    return FitResult(name, model, time.perf_counter() - start)


def glm_relativities(model: Pipeline) -> pd.Series:
    """exp(coefficient) per design column: the multiplicative effect on frequency.

    For a one-hot column it is the factor for that level (relative to the average level, as no
    level is dropped); for a scaled numeric column it is the factor per one standard deviation.
    """
    names = model[0][-1].get_feature_names_out()
    return pd.Series(np.exp(model[-1].coef_), index=names, name="relativity")


def score(result: FitResult, df: pd.DataFrame) -> dict[str, float]:
    """Deviance and total-claims ratio of a fitted model on one dataset."""
    pred = result.model.predict(df[RAW_FEATURES])
    return {
        "deviance": poisson_deviance(df["Frequency"], pred, df["Exposure"]),
        "claims_ratio": total_claims_ratio(df["ClaimNb"], pred, df["Exposure"]),
    }


def compare(results: list[FitResult], train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """One row per model: train/test deviance, D² vs the first model, claims ratio, train time."""
    rows = []
    for r in results:
        tr, te = score(r, train), score(r, test)
        rows.append(
            {
                "model": r.name,
                "train_deviance": tr["deviance"],
                "test_deviance": te["deviance"],
                "test_claims_ratio": te["claims_ratio"],
                "train_seconds": r.train_seconds,
            }
        )
    table = pd.DataFrame(rows).set_index("model")
    null_dev = table["test_deviance"].iloc[0]
    table.insert(2, "test_D2", [deviance_explained(d, null_dev) for d in table["test_deviance"]])
    return table


def main() -> None:
    """Fit both baselines on the fixed split, print and save the comparison."""
    train, test = load_clean_split()
    print(f"Train: {len(train):,} policies   Test: {len(test):,} policies")
    results = [fit_dummy(train), fit_glm(train)]
    table = compare(results, train, test)
    print(table.round(4).to_string())
    REPORTS.mkdir(exist_ok=True)
    table.round(6).to_csv(REPORTS / "baseline_results.csv")
    print(f"Saved {REPORTS / 'baseline_results.csv'}")


if __name__ == "__main__":
    main()
