"""Evaluation metrics for claim-frequency models.

Phase 2 needs only the core metric; Lorenz/Gini and calibration are added in phase 4.
"""

import numpy as np
from sklearn.metrics import mean_poisson_deviance


def poisson_deviance(y_freq: np.ndarray, pred_freq: np.ndarray, exposure: np.ndarray) -> float:
    """Exposure-weighted mean Poisson deviance of predicted vs observed frequency (lower is better).

    Each policy's deviance 2*[y*log(y/mu) - (y - mu)] is weighted by its exposure, so a policy
    observed for a full year counts four times as much as one observed for three months.
    """
    return float(mean_poisson_deviance(y_freq, pred_freq, sample_weight=exposure))


def deviance_explained(dev_model: float, dev_null: float) -> float:
    """Share of the constant model's deviance removed by the model (a pseudo R², 'D²')."""
    return 1.0 - dev_model / dev_null


def total_claims_ratio(claims: np.ndarray, pred_freq: np.ndarray, exposure: np.ndarray) -> float:
    """Predicted total claims / observed total claims. 1.0 means the portfolio total is right."""
    return float(np.sum(pred_freq * exposure) / np.sum(claims))
