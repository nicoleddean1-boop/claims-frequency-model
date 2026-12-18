import numpy as np
import pytest

from claims_freq.evaluate import (
    bootstrap_metrics,
    calibration_table,
    gini,
    lorenz_curve,
    poisson_deviance,
    unit_poisson_deviance,
)


@pytest.fixture
def toy():
    rng = np.random.default_rng(1)
    n = 4000
    exposure = rng.uniform(0.1, 1, n)
    true = rng.gamma(2, 0.05, n)
    claims = rng.poisson(true * exposure)
    return claims, exposure, true


def test_unit_deviance_matches_sklearn(toy):
    claims, exposure, true = toy
    y = claims / exposure
    manual = np.sum(exposure * unit_poisson_deviance(y, true)) / exposure.sum()
    assert manual == pytest.approx(poisson_deviance(y, true, exposure))
    assert (unit_poisson_deviance(y, true) >= 0).all()


def test_lorenz_endpoints_and_gini_ordering(toy):
    claims, exposure, true = toy
    x, y = lorenz_curve(claims, true, exposure)
    assert (x[0], y[0], x[-1], y[-1]) == (0, 0, 1, 1)
    assert np.all(np.diff(x) >= 0)
    rng = np.random.default_rng(2)
    assert gini(claims, true, exposure) > 0.1
    assert abs(gini(claims, rng.uniform(size=len(true)), exposure)) < 0.05
    assert gini(claims, -true, exposure) < 0


def test_calibration_table_sums_and_bins(toy):
    claims, exposure, true = toy
    t = calibration_table(claims, true, exposure)
    assert list(t.index) == list(range(1, 11))
    assert t["observed_claims"].sum() == claims.sum()
    assert t["predicted_claims"].sum() == pytest.approx(np.sum(true * exposure))
    assert t["exposure"].std() / t["exposure"].mean() < 0.01
    assert t["predicted_freq"].is_monotonic_increasing


def test_bootstrap_gain_is_positive_for_true_model(toy):
    claims, exposure, true = toy
    preds = {"const": np.full(len(true), true.mean()), "true": true}
    boot = bootstrap_metrics(claims, exposure, preds, baseline="const", n_boot=50)
    assert boot.loc["true", "deviance_gain_vs_const_lo"] > 0
    assert boot.loc["true", "gini_lo"] > 0
