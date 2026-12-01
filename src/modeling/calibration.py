"""Platt (sigmoid) calibration stored as two plain floats.

Storing parameters instead of a fitted estimator keeps the serving artifact small
and avoids version-coupled pickles. Sigmoid calibration is monotonic, so ranking
metrics and cost-optimal decisions are unchanged; only probability quality moves.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

_EPS = 1e-12


def to_logit(scores) -> np.ndarray:
    s = np.clip(np.asarray(scores, dtype=float), _EPS, 1 - _EPS)
    return np.log(s / (1 - s))


def fit_platt(raw_scores, y_true) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    if len(np.unique(y)) != 2:
        raise ValueError("Calibration data must contain both classes.")
    model = LogisticRegression(C=1e6, max_iter=1000)
    model.fit(to_logit(raw_scores).reshape(-1, 1), y)
    slope = float(model.coef_[0, 0])
    if slope <= 0:
        raise ValueError("Calibration slope must be positive to preserve ranking.")
    return {"method": "platt_sigmoid_on_logit", "slope": slope,
            "intercept": float(model.intercept_[0])}


def apply_platt(raw_scores, params: dict) -> np.ndarray:
    z = params["slope"] * to_logit(raw_scores) + params["intercept"]
    return 1.0 / (1.0 + np.exp(-z))
