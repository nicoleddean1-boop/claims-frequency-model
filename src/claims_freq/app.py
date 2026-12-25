"""Interactive demo: price one policy and see why.

Run (after `uv run claims-freq train`):
    uv run claims-freq app
or  uv run streamlit run src/claims_freq/app.py

Tab 1 "Price a policy": set a driver and car with the controls; both models predict the claim
frequency, and a SHAP breakdown shows which features push this policy's risk up or down.
Tab 2 "Project results": the comparison table and the main figures from reports/.
"""

import os
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from claims_freq.features import RAW_FEATURES
from claims_freq.gbm import CATEGORIES, to_tree_frame

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
REPORTS = ROOT / "reports"
PORTFOLIO_FREQUENCY = 0.1006  # total claims / total exposure, full dataset (EDA)

UP, DOWN = "#f47230", "#257de0"  # raises risk / lowers risk

LABELS = {
    "BonusMalus": "Bonus-malus",
    "DrivAge": "Driver age",
    "VehAge": "Vehicle age",
    "VehPower": "Vehicle power",
    "VehBrand": "Vehicle brand",
    "VehGas": "Fuel",
    "Density": "Population density",
    "Area": "Area",
    "Region": "Region",
}


@st.cache_resource(show_spinner=False)
def load_models(models_dir: Path) -> dict:
    """The saved GLM and LightGBM bundles; trains and saves them first if none exist.

    Saved models are kept out of git, so a fresh deployment (e.g. Streamlit Community Cloud)
    starts without them: it then downloads the public data and trains, exactly as
    `claims-freq train` does, once per server start.
    """
    if not (models_dir / "lgbm.joblib").exists():
        train_and_save(models_dir)
    return {
        "glm": joblib.load(models_dir / "glm.joblib"),
        "lgbm": joblib.load(models_dir / "lgbm.joblib"),
    }


def train_and_save(models_dir: Path) -> None:
    """Download the data, fit GLM and tuned LightGBM on the fixed train split, save them."""
    import json

    from claims_freq.cli import save_models, train_models
    from claims_freq.config import load_config
    from claims_freq.data import clean, load_raw, split

    config = load_config()
    with st.status("First start: training the models (about 1–2 minutes)…", expanded=True) as s:
        st.write("Downloading the public freMTPL2freq data (678,013 policies)…")
        train, _ = split(clean(load_raw()), test_size=config["test_size"], seed=config["seed"])
        st.write("Training the Poisson GLM and the tuned LightGBM…")
        params = json.loads(config["paths"]["lgbm_params"].read_text())
        save_models(train_models(train, config["glm"]["alpha"], params), models_dir)
        s.update(label="Models trained.", state="complete", expanded=False)


def shap_breakdown(lgbm_bundle: dict, policy: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Exact TreeSHAP for one policy, as multiplicative factors on frequency.

    LightGBM predicts log-frequency = base + sum of SHAP values, so frequency =
    exp(base) x product of exp(SHAP). Each exp(SHAP) is a factor such as x1.35 or x0.80.
    """
    tree = lgbm_bundle["model"]
    contrib = tree.model.predict(to_tree_frame(policy, tree.features), pred_contrib=True)[0]
    factors = pd.DataFrame(
        {
            "feature": [LABELS.get(f, f) for f in tree.features],
            "value": [str(policy.iloc[0][f]) for f in tree.features],
            "factor": np.exp(contrib[:-1]),
        }
    )
    factors["label"] = factors["feature"] + " (" + factors["value"] + ")"
    factors["effect"] = np.where(factors["factor"] >= 1, "raises risk", "lowers risk")
    factors["change_pct"] = (factors["factor"] - 1) * 100
    return factors.sort_values("change_pct"), float(np.exp(contrib[-1]))


def policy_inputs() -> pd.DataFrame:
    """Sidebar controls -> a one-row policy table with the raw feature columns."""
    sb = st.sidebar
    sb.header("Policy")
    sb.caption("Start from a typical policy, then change one thing at a time.")
    drivage = sb.slider("Driver age", 18, 90, 40)
    bonus = sb.slider("Bonus-malus (50 = best, no recent claims)", 50, 150, 50)
    vehage = sb.slider("Vehicle age (years)", 0, 25, 5)
    power = sb.slider("Vehicle power (4 = small, 15 = powerful)", 4, 15, 6)
    gas = sb.radio("Fuel", CATEGORIES["VehGas"], index=1, horizontal=True)
    brand = sb.selectbox("Vehicle brand", CATEGORIES["VehBrand"], index=3)
    sb.divider()
    density = sb.select_slider(
        "Population density (people per km²)",
        options=[10, 50, 100, 300, 1000, 3000, 10000, 27000],
        value=300,
    )
    area = sb.select_slider("Area (A = rural … F = urban)", options=CATEGORIES["Area"], value="C")
    region = sb.selectbox("Region", CATEGORIES["Region"], index=4)
    return pd.DataFrame(
        [
            {
                "Area": area,
                "VehPower": power,
                "VehAge": vehage,
                "DrivAge": drivage,
                "BonusMalus": bonus,
                "VehBrand": brand,
                "VehGas": gas,
                "Density": density,
                "Region": region,
            }
        ]
    )[RAW_FEATURES]


def factor_chart(factors: pd.DataFrame) -> alt.Chart:
    """Horizontal bars: % change in frequency from each feature, coloured by direction."""
    order = factors["label"].tolist()[::-1]
    base = alt.Chart(factors).encode(
        y=alt.Y(
            "label:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=260)
        ),
        tooltip=[
            alt.Tooltip("feature:N", title="Feature"),
            alt.Tooltip("value:N", title="This policy"),
            alt.Tooltip("factor:Q", title="Multiplier", format=".2f"),
        ],
    )
    bars = base.mark_bar(cornerRadius=3, height=22).encode(
        x=alt.X("change_pct:Q", title="Effect on claim frequency (%)"),
        color=alt.Color(
            "effect:N",
            scale=alt.Scale(domain=["raises risk", "lowers risk"], range=[UP, DOWN]),
            legend=alt.Legend(title=None, orient="bottom"),
        ),
    )
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#8c8c8c").encode(x="x:Q")
    return (bars + rule).properties(height=360)


def price_tab(models: dict) -> None:
    """Predict one policy with both models and explain the LightGBM prediction."""
    policy = policy_inputs()
    lgbm_freq = float(models["lgbm"]["model"].predict(policy)[0])
    glm_freq = float(models["glm"]["model"].predict(policy)[0])

    st.subheader("Predicted claim frequency")
    c1, c2, c3 = st.columns(3)
    c1.metric("LightGBM", f"{lgbm_freq:.3f}", help="Expected claims per policy-year")
    c2.metric("Poisson GLM", f"{glm_freq:.3f}")
    c3.metric(
        "vs portfolio average",
        f"{lgbm_freq / PORTFOLIO_FREQUENCY:.2f}×",
        help=f"Portfolio average = {PORTFOLIO_FREQUENCY} claims per policy-year",
    )
    per_100 = lgbm_freq * 100
    years = 1 / lgbm_freq if lgbm_freq > 0 else float("inf")
    st.markdown(
        f"**In plain words:** about **{per_100:.0f} claims per 100 such drivers per year**, "
        f"or one claim every **{years:.0f} years** for one driver."
    )

    st.subheader("Why? What drives this prediction")
    factors, start = shap_breakdown(models["lgbm"], policy)
    st.caption(
        f"LightGBM starts from {start:.3f} claims per year, then each feature multiplies it up "
        "(orange) or down (blue). The multipliers combine to give the prediction above. "
        "Computed with exact SHAP values; hover a bar for details."
    )
    st.altair_chart(factor_chart(factors), use_container_width=True)
    top = factors.iloc[(factors["change_pct"]).abs().argsort()[::-1]].head(2)
    reasons = " and ".join(
        f"**{r.feature}** ({'+' if r.change_pct >= 0 else ''}{r.change_pct:.0f}%)"
        for r in top.itertuples()
    )
    st.markdown(f"The biggest effects for this policy: {reasons}.")


def results_tab() -> None:
    """Comparison table and the key figures saved by the evaluation scripts."""
    st.subheader("Model comparison on 169,504 test policies")
    results = REPORTS / "results.csv"
    if results.exists():
        table = pd.read_csv(results, index_col="model")
        cols = {
            "test_deviance": "Test deviance ↓",
            "test_D2": "D²",
            "test_gini": "Gini ↑",
            "claims_ratio": "Predicted / observed claims",
            "train_seconds": "Train time (s)",
        }
        st.dataframe(table[list(cols)].rename(columns=cols).round(3), use_container_width=True)
    figures = [
        ("lorenz_curves.png", "Ranking: Lorenz curves (lower curve = better ranking)"),
        ("calibration_deciles.png", "Level: predicted vs observed claims by risk decile"),
        ("subsampling_tradeoff.png", "Subsampling: accuracy vs training time"),
        ("pdp_glm_vs_lgbm.png", "What the models learned: GLM vs LightGBM effect curves"),
    ]
    for name, caption in figures:
        path = REPORTS / "figures" / name
        if path.exists():
            st.markdown(f"**{caption}**")
            st.image(str(path), use_container_width=True)


def main() -> None:
    """Page layout: title, then the two tabs."""
    st.set_page_config(page_title="Claim frequency demo", page_icon="🚗", layout="wide")
    st.title("Motor claim-frequency model")
    st.caption(
        "Poisson GLM vs LightGBM on 678,013 French motor policies (freMTPL2freq). "
        "Predictions are expected claims per policy-year."
    )
    models = load_models(MODELS_DIR)
    tab1, tab2 = st.tabs(["Price a policy", "Project results"])
    with tab1:
        price_tab(models)
    with tab2:
        results_tab()


main()
