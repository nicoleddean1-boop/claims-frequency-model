"""FastAPI service: score one policy's expected claim frequency.

Run locally (after `uv run claims-freq train`):
    uv run uvicorn claims_freq.api:app --port 8000
    curl -X POST localhost:8000/predict -H 'content-type: application/json' \\
      -d '{"Area":"C","VehPower":6,"VehAge":3,"DrivAge":40,"BonusMalus":50,
           "VehBrand":"B12","VehGas":"Regular","Density":1200,"Region":"R24","Exposure":1}'
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from claims_freq.features import RAW_FEATURES
from claims_freq.gbm import CATEGORIES

MODEL_PATH = Path(
    os.environ.get("MODEL_PATH", Path(__file__).resolve().parents[2] / "models" / "lgbm.joblib")
)

Area = Literal["A", "B", "C", "D", "E", "F"]
VehBrand = Literal[tuple(CATEGORIES["VehBrand"])]  # type: ignore[valid-type]
Region = Literal[tuple(CATEGORIES["Region"])]  # type: ignore[valid-type]


class Policy(BaseModel):
    """One motor policy, with the same columns and ranges as freMTPL2freq."""

    Area: Area
    VehPower: int = Field(ge=1, le=20, description="vehicle power band")
    VehAge: int = Field(ge=0, le=100, description="vehicle age, years")
    DrivAge: int = Field(ge=18, le=100, description="driver age, years")
    BonusMalus: int = Field(ge=50, le=230, description="bonus-malus level (50 = best)")
    VehBrand: VehBrand
    VehGas: Literal["Regular", "Diesel"]
    Density: int = Field(ge=1, le=30000, description="inhabitants per km² of the home town")
    Region: Region
    Exposure: float = Field(default=1.0, gt=0, le=1, description="policy-years to price")


class Prediction(BaseModel):
    """Model output for one policy."""

    frequency: float = Field(description="expected claims per policy-year")
    expected_claims: float = Field(description="frequency x exposure")
    model: str


app = FastAPI(title="Claim frequency model", version="0.1.0")


@lru_cache(maxsize=1)
def get_model() -> dict:
    """Load the saved model bundle once (path from MODEL_PATH)."""
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict:
    """Liveness check; also reports whether the model file is present."""
    return {"status": "ok", "model_file_found": MODEL_PATH.exists()}


@app.post("/predict", response_model=Prediction)
def predict(policy: Policy) -> Prediction:
    """Expected claim frequency for one policy."""
    bundle = get_model()
    row = pd.DataFrame([policy.model_dump()])[RAW_FEATURES]
    freq = float(bundle["model"].predict(row)[0])
    return Prediction(frequency=freq, expected_claims=freq * policy.Exposure, model=bundle["name"])
