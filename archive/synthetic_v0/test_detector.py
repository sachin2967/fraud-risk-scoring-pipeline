"""Unit tests for the hybrid fraud detector."""

import numpy as np
import pandas as pd
import pytest

from archive.synthetic_v0.fraud_detector import HybridFraudDetector


def test_model_training_and_prediction_do_not_need_local_artifacts():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"signal": rng.normal(size=600), "noise": rng.normal(size=600)})
    y = pd.Series((X.signal > 1.0).astype(int))
    detector = HybridFraudDetector()
    detector.train(X.iloc[:450], y.iloc[:450], X.iloc[450:], y.iloc[450:])
    assert detector.lgbm_model is not None
    assert detector.isolation_forest is not None
    assert np.isfinite(detector.optimal_threshold)
    result = detector.predict_risk(X.iloc[[0]].to_numpy())
    assert "fraud_probability" in result
    assert result["decision"] in {"BLOCK_TRANSACTION", "REQUIRE_STEP_UP_AUTH", "MANUAL_REVIEW", "APPROVE"}


def test_training_requires_both_classes_for_threshold_selection():
    detector = HybridFraudDetector()
    X = pd.DataFrame({"signal": [0.0, 1.0, 0.1, 0.9]})
    y = pd.Series([0, 1, 0, 1])
    with pytest.raises(ValueError, match="both classes"):
        detector.train(X, y, X.iloc[:2], pd.Series([0, 0]))


def test_block_tier_never_fires_below_selected_threshold():
    """A score above 0.75 but below a higher selected threshold must not be blocked."""

    class FixedScore:
        def predict_proba(self, X):
            return np.array([[0.2, 0.8]])

    class NoAnomaly:
        def score_samples(self, X):
            return np.array([0.0])

    detector = HybridFraudDetector()
    detector.lgbm_model = FixedScore()
    detector.isolation_forest = NoAnomaly()
    detector.optimal_threshold = 0.9
    result = detector.predict_risk(np.zeros((1, 2)))
    assert result["decision"] == "APPROVE"
    assert not result["risk_triggered"]

    detector.optimal_threshold = 0.5
    assert detector.predict_risk(np.zeros((1, 2)))["decision"] == "BLOCK_TRANSACTION"


def test_predict_risk_requires_training():
    with pytest.raises(ValueError, match="trained"):
        HybridFraudDetector().predict_risk(np.zeros((1, 2)))
