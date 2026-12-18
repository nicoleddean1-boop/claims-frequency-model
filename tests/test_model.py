import numpy as np

from claims_freq.data import split
from claims_freq.evaluate import poisson_deviance
from claims_freq.features import RAW_FEATURES, make_glm_preprocessor
from claims_freq.model import compare, fit_dummy, fit_glm, glm_relativities


def test_clean_strips_vehgas_quotes(policies):
    assert set(policies["VehGas"]) == {"Regular", "Diesel"}


def test_split_sizes_and_reproducible(policies):
    train, test = split(policies)
    assert len(test) == round(0.25 * len(policies))
    assert len(train) + len(test) == len(policies)
    assert split(policies)[1].index.equals(test.index)


def test_preprocessor_shape_and_no_nans(policies):
    x = make_glm_preprocessor().fit_transform(policies[RAW_FEATURES])
    assert x.shape[0] == len(policies)
    assert not np.isnan(x).any()


def test_deviance_non_negative_and_zero_for_perfect_fit(policies):
    y, w = policies["Frequency"], policies["Exposure"]
    assert poisson_deviance(y, np.full(len(y), y.mean()), w) >= 0
    assert poisson_deviance(y + 0.1, y + 0.1, w) < 1e-12


def test_glm_beats_constant_baseline(policies):
    train, test = split(policies)
    table = compare([fit_dummy(train), fit_glm(train)], train, test)
    assert table.loc["Poisson GLM", "test_deviance"] < table.loc["Constant mean", "test_deviance"]
    preds = fit_glm(train).model.predict(test[RAW_FEATURES])
    assert (preds > 0).all()


def test_glm_recovers_bonus_malus_direction(policies):
    rel = glm_relativities(fit_glm(policies).model)
    assert rel["scale__BonusMalusCap"] > 1
