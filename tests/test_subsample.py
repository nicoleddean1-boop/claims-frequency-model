import numpy as np
import pytest

from claims_freq.subsample import (
    draw_subsample,
    fit_subsample,
    run_experiment,
    split_by_policy,
    summarise,
)

SMALL_PARAMS = {
    "learning_rate": 0.1,
    "num_leaves": 8,
    "min_child_samples": 50,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
}


@pytest.mark.parametrize("method", ["random", "stratified", "balanced", "balanced_unweighted"])
def test_subsample_size_and_reproducible(policies, method):
    sub, w = draw_subsample(policies, 0.2, method, seed=3)
    assert len(sub) == len(w) == round(0.2 * len(policies))
    again, _ = draw_subsample(policies, 0.2, method, seed=3)
    assert sub.index.equals(again.index)


def test_stratified_keeps_claim_share(policies):
    sub, _ = draw_subsample(policies, 0.2, "stratified", seed=0)
    full_share = (policies["ClaimNb"] > 0).mean()
    assert (sub["ClaimNb"] > 0).mean() == pytest.approx(full_share, abs=0.002)


def test_balanced_weights_recover_population_frequency(policies):
    sub, w = draw_subsample(policies, 0.5, "balanced", seed=0)
    assert (sub["ClaimNb"] > 0).mean() == pytest.approx(0.20, abs=0.001)
    true_freq = policies["ClaimNb"].sum() / policies["Exposure"].sum()
    naive = sub["ClaimNb"].sum() / sub["Exposure"].sum()
    weighted = np.sum(w * sub["ClaimNb"]) / np.sum(w * sub["Exposure"])
    assert naive > 2 * true_freq  # oversampling claims inflates the raw frequency
    assert weighted == pytest.approx(true_freq, rel=0.1)  # reweighting removes the bias


def test_balanced_oversamples_with_replacement_when_needed(policies):
    sub, _ = draw_subsample(policies, 1.0, "balanced", seed=0)
    n_claim_policies = (policies["ClaimNb"] > 0).sum()
    assert (sub["ClaimNb"] > 0).sum() > n_claim_policies
    assert not sub.index.is_unique


def test_fit_subsample_returns_positive_factor(policies):
    sub, w = draw_subsample(policies, 0.5, "balanced", seed=0)
    model, seconds, factor = fit_subsample(sub, w, SMALL_PARAMS, seed=0, max_rounds=30)
    assert seconds > 0 and factor > 0
    assert model.best_iteration_ <= 30


def test_run_experiment_table(policies):
    train, test = policies.iloc[:4000], policies.iloc[4000:]
    runs = run_experiment(train, test, SMALL_PARAMS, [0.5], ["random", "balanced"], [0, 1], 20)
    assert len(runs) == 4
    assert runs[["test_deviance", "test_gini"]].notna().all().all()
    assert (runs["test_deviance"] >= 0).all()
    summary = summarise(runs)
    assert set(summary.index.get_level_values("method")) == {"random", "balanced"}


def test_split_by_policy_keeps_duplicates_together(policies):
    sub, _ = draw_subsample(policies, 1.0, "balanced", seed=0)
    fit_pos, val_pos = split_by_policy(sub, seed=0)
    assert len(fit_pos) + len(val_pos) == len(sub)
    assert not set(sub.index[fit_pos]) & set(sub.index[val_pos])


def test_split_by_policy_matches_plain_split_without_duplicates(policies):
    from sklearn.model_selection import train_test_split

    sub, _ = draw_subsample(policies, 0.3, "random", seed=0)
    _, plain_val = train_test_split(np.arange(len(sub)), test_size=0.2, random_state=0)
    _, val_pos = split_by_policy(sub, seed=0)
    assert set(val_pos) == set(plain_val)
