import pandas as pd

from claims_freq.data import clean


def _toy() -> pd.DataFrame:
    return pd.DataFrame({"ClaimNb": [0, 1, 9], "Exposure": [0.5, 1.8, 0.25]})


def test_clean_caps_claims_and_exposure():
    out = clean(_toy())
    assert out["ClaimNb"].max() == 4
    assert out["Exposure"].max() == 1


def test_frequency_is_claims_over_exposure():
    out = clean(_toy())
    assert out.loc[2, "Frequency"] == 4 / 0.25


def test_clean_does_not_modify_input():
    df = _toy()
    clean(df)
    assert df["ClaimNb"].max() == 9
