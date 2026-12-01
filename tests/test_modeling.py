"""Tests for model-development v2 utilities and the explainable scoring contract."""

import json
import sys
import types

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import api.app as api_module
from src.modeling.calibration import apply_platt, fit_platt
from src.modeling.evaluation import (
    alert_budget_metrics,
    bootstrap_ci,
    expected_calibration_error,
    paired_bootstrap_difference,
)
from src.modeling.explain import contributions, model_logit, reason_codes
from src.modeling.registry import ModelRegistry, promote_artifact, promotion_gate
from src.modeling.tracking import ExperimentTracker

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(3000, 29)), columns=FEATURES)
    logits = 2.5 * x["V1"] - 2.0 * x["V2"] - 5.0
    y = (rng.random(len(x)) < 1 / (1 + np.exp(-logits))).astype(int)
    return x, y


# ------------------------------------------------------------------ evaluation
def test_bootstrap_ci_brackets_estimate(synthetic):
    x, y = synthetic
    ci = bootstrap_ci(y, x["V1"].to_numpy(), n_resamples=200)
    assert ci["lower"] <= ci["estimate"] <= ci["upper"]
    assert ci["estimate"] == pytest.approx(average_precision_score(y, x["V1"]))


def test_bootstrap_rejects_single_class():
    with pytest.raises(ValueError):
        bootstrap_ci(np.zeros(10), np.linspace(0, 1, 10))


def test_paired_difference_prefers_informative_scores(synthetic):
    x, y = synthetic
    good = x["V1"] - x["V2"]
    noise = np.random.default_rng(1).normal(size=len(y))
    result = paired_bootstrap_difference(y, good, noise, n_resamples=200)
    assert result["difference"] > 0
    assert result["probability_challenger_better"] > 0.99


def test_alert_budget_counts_top_k():
    y = np.array([1, 0, 1, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3])
    rows = alert_budget_metrics(y, s, budgets=(1, 3, 100))
    assert rows[0] == {"alerts_reviewed": 1, "fraud_caught": 1,
                       "precision_at_k": 1.0, "recall_at_k": 0.5}
    assert rows[1]["fraud_caught"] == 2
    assert rows[2]["alerts_reviewed"] == 6  # capped at population size


def test_ece_zero_for_perfectly_calibrated_bins():
    y = np.array([0, 0, 1, 1] * 25)
    p = np.full(100, 0.5)
    assert expected_calibration_error(y, p, n_bins=1) == pytest.approx(0.0)


# ------------------------------------------------------------------ calibration
def test_platt_is_monotonic_and_improves_brier(synthetic):
    x, y = synthetic
    raw = 1 / (1 + np.exp(-(x["V1"] - x["V2"])))  # miscalibrated scores
    params = fit_platt(raw, y)
    calibrated = apply_platt(raw, params)
    assert params["slope"] > 0
    order = np.argsort(raw.to_numpy())
    assert np.all(np.diff(calibrated[order]) >= -1e-12)
    assert np.mean((calibrated - y) ** 2) < np.mean((raw - y) ** 2)


# ------------------------------------------------------------------ explanations
@pytest.mark.parametrize("family", ["lightgbm", "logistic"])
def test_contributions_are_additive(synthetic, family):
    x, y = synthetic
    if family == "lightgbm":
        model = LGBMClassifier(n_estimators=30, num_leaves=7, verbosity=-1, n_jobs=1)
    else:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(x, y)
    contrib, base = contributions(model, x.iloc[:50])
    assert contrib.shape == (50, 29)
    np.testing.assert_allclose(contrib.sum(1) + base, model_logit(model, x.iloc[:50]),
                               atol=1e-6)
    # The two informative features dominate the explanation.
    top = np.argsort(-np.abs(contrib).mean(0))[:2]
    assert {FEATURES[i] for i in top} == {"V1", "V2"}


def test_reason_codes_only_positive_and_sorted():
    codes = reason_codes(["a", "b", "c", "d"], np.array([1.0, 2.0, 3.0, 4.0]),
                         np.array([0.5, -1.0, 2.0, 0.1]), top_k=3)
    assert [c["feature"] for c in codes] == ["c", "a", "d"]
    assert reason_codes(["a"], np.array([1.0]), np.array([-0.2])) == []


def test_unsupported_model_raises_type_error():
    with pytest.raises(TypeError):
        contributions(object(), pd.DataFrame({"a": [1.0]}))


# ------------------------------------------------------------------ registry & gate
def test_gate_blocks_worse_or_slow_challenger(synthetic):
    x, y = synthetic
    good, weak = (x["V1"] - x["V2"]).to_numpy(), x["V1"].to_numpy()
    passed = promotion_gate(y, good, weak, challenger_latency_p95_ms=1.0,
                            n_resamples=200)
    assert passed["promote"]
    worse = promotion_gate(y, weak, good, challenger_latency_p95_ms=1.0,
                           n_resamples=200)
    assert not worse["promote"]
    slow = promotion_gate(y, good, weak, challenger_latency_p95_ms=50.0,
                          n_resamples=200)
    assert not slow["promote"] and not slow["checks"]["latency_within_budget"]


def test_registry_promotion_archives_previous_champion(tmp_path):
    registry = ModelRegistry(tmp_path / "registry.json")
    v1 = registry.register({"name": "v1"})
    registry.promote(v1, {"reason": "bootstrap"})
    v2 = registry.register({"name": "v2"})
    assert registry.champion()["name"] == "v1"
    registry.promote(v2, {"reason": "gate"})
    stages = {m["name"]: m["stage"] for m in registry.load()["models"]}
    assert stages == {"v1": "archived", "v2": "champion"}
    with pytest.raises(KeyError):
        registry.promote(99, {})


def test_promote_artifact_checks_gate_hash_and_archives(tmp_path):
    import hashlib

    registry = ModelRegistry(tmp_path / "registry.json")
    serving = tmp_path / "serving.joblib"
    serving.write_bytes(b"old-model")
    candidate = tmp_path / "candidate.joblib"
    candidate.write_bytes(b"new-model")
    digest = hashlib.sha256(b"new-model").hexdigest()
    rejected = registry.register({"name": "bad", "artifact_sha256": digest,
                                  "validation_gate": {"promote": False}})
    with pytest.raises(PermissionError):
        promote_artifact(registry, rejected, candidate, serving)
    wrong_hash = registry.register({"name": "tampered", "artifact_sha256": "0" * 64,
                                    "validation_gate": {"promote": True, "checks": {}}})
    with pytest.raises(ValueError):
        promote_artifact(registry, wrong_hash, candidate, serving)
    assert serving.read_bytes() == b"old-model"  # nothing deployed on refusal

    good = registry.register({"name": "good", "artifact_sha256": digest,
                              "validation_gate": {"promote": True, "checks": {}}})
    archived = promote_artifact(registry, good, candidate, serving)
    assert serving.read_bytes() == b"new-model"
    assert archived.read_bytes() == b"old-model"
    assert registry.champion()["name"] == "good"


# ------------------------------------------------------------------ tracking
def test_tracker_appends_runs_and_marks_failures(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    tracker = ExperimentTracker(tmp_path, "exp")
    with tracker.start_run("ok") as run:
        run.log_params({"a": 1, "nested": {"x": 1}})
        run.log_metrics({"ap": np.float64(0.5)})
    with pytest.raises(RuntimeError), tracker.start_run("bad"):
        raise RuntimeError("boom")
    runs = tracker.runs()
    assert [r["status"] for r in runs] == ["FINISHED", "FAILED"]
    assert runs[0]["params"]["nested"] == "{'x': 1}"
    assert runs[0]["metrics"]["ap"] == 0.5


def test_tracker_mirrors_to_mlflow_when_configured(tmp_path, monkeypatch):
    calls = []

    class FakeRunContext:
        def __enter__(self):
            calls.append("enter")

        def __exit__(self, *exc):
            calls.append("exit")

    fake = types.SimpleNamespace(
        set_experiment=lambda name: calls.append(("experiment", name)),
        start_run=lambda run_name: FakeRunContext(),
        log_params=lambda p: calls.append(("params", p)),
        log_metrics=lambda m: calls.append(("metrics", m)),
        set_tags=lambda t: calls.append(("tags", t)),
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    tracker = ExperimentTracker(tmp_path, "exp")
    with tracker.start_run("r") as run:
        run.log_metrics({"ap": 0.7})
    assert ("experiment", "exp") in calls and ("metrics", {"ap": 0.7}) in calls
    assert calls[-1] == "exit"


# ------------------------------------------------------------------ API contract
def test_api_returns_calibration_and_reason_codes(synthetic, monkeypatch):
    x, y = synthetic
    model = LGBMClassifier(n_estimators=30, num_leaves=7, verbosity=-1, n_jobs=1)
    model.fit(x, y)
    monkeypatch.setattr(api_module, "artifact", {
        "schema_version": "fraud-artifact-v2",
        "model": model,
        "model_name": "lightgbm_test",
        "threshold": 0.5,
        "calibration": {"method": "platt", "slope": 1.0, "intercept": -1.0},
        "feature_names": FEATURES,
        "dataset_id": 1597,
        "dataset_version": 1,
    })
    payload = {"transaction_id": "TXN_EXPLAIN_1", "amount": 10.0,
               "pca_features": [3.0, -3.0] + [0.0] * 26}
    body = TestClient(api_module.app).post("/api/score", json=payload).json()
    assert 0 < body["calibrated_fraud_probability"] < body["fraud_risk_score"]
    assert body["reason_codes"][0]["feature"] in {"V1", "V2"}
    assert all(c["log_odds_contribution"] > 0 for c in body["reason_codes"])
    json.dumps(body, allow_nan=False)  # ledger-serializable
