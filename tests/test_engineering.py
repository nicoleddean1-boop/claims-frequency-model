import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from claims_freq import api
from claims_freq.cli import load_models, main, save_models, train_models
from claims_freq.config import load_config
from claims_freq.data import split

SMALL_PARAMS = {
    "learning_rate": 0.1,
    "num_leaves": 8,
    "min_child_samples": 50,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "n_estimators": 30,
}
POLICY = {
    "Area": "C",
    "VehPower": 6,
    "VehAge": 3,
    "DrivAge": 40,
    "BonusMalus": 50,
    "VehBrand": "B12",
    "VehGas": "Regular",
    "Density": 1200,
    "Region": "R24",
    "Exposure": 0.5,
}


@pytest.fixture(scope="module")
def trained(policies, tmp_path_factory):
    train, test = split(policies)
    models_dir = tmp_path_factory.mktemp("models")
    save_models(train_models(train, 1e-4, SMALL_PARAMS), models_dir)
    return models_dir, test


def test_config_loads():
    config = load_config()
    assert config["seed"] == 0 and config["test_size"] == 0.25
    assert config["paths"]["lgbm_params"].name == "lgbm_best_params.json"
    params = json.loads(config["paths"]["lgbm_params"].read_text())
    assert params["n_estimators"] > 0


def test_saved_models_round_trip(trained):
    models_dir, test = trained
    models = load_models(models_dir)
    assert [m.name for m in models] == ["Constant mean", "Poisson GLM", "LightGBM (tuned)"]
    for m in models:
        pred = m.model.predict(test)
        assert pred.shape == (len(test),) and np.isfinite(pred).all() and (pred > 0).all()


def test_api_health_and_predict(trained, monkeypatch):
    models_dir, _ = trained
    monkeypatch.setattr(api, "MODEL_PATH", models_dir / "lgbm.joblib")
    api.get_model.cache_clear()
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok", "model_file_found": True}
    body = client.post("/predict", json=POLICY).json()
    assert body["frequency"] > 0
    assert body["expected_claims"] == pytest.approx(body["frequency"] * 0.5)
    api.get_model.cache_clear()


def test_api_rejects_invalid_policy(trained, monkeypatch):
    client = TestClient(api.app)
    assert client.post("/predict", json={**POLICY, "DrivAge": 12}).status_code == 422
    assert client.post("/predict", json={**POLICY, "Region": "R99"}).status_code == 422


def test_cli_requires_a_command():
    with pytest.raises(SystemExit):
        main([])


def test_streamlit_app_renders_prediction(trained, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    models_dir, _ = trained
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    app_file = Path(__file__).resolve().parents[1] / "src" / "claims_freq" / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=60).run()
    assert not at.exception
    lgbm = next(m for m in at.metric if m.label == "LightGBM")
    assert float(lgbm.value) > 0
    at.sidebar.slider[0].set_value(20).run()  # driver age 20
    assert not at.exception
