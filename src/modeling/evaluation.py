"""Evaluation helpers for rare-event classifiers.

With ~50 frauds in a test window, a single point estimate of average precision
is noisy. These helpers report uncertainty (stratified bootstrap), paired model
comparisons, alert-budget metrics and calibration error.
"""

from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

Metric = Callable[[np.ndarray, np.ndarray], float]


def _validate(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.shape != y.shape or not len(y):
        raise ValueError("Expected aligned, nonempty 1-D labels and scores.")
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("Labels must be binary and contain both classes.")
    if not np.isfinite(s).all():
        raise ValueError("Scores must be finite.")
    return y, s


def _stratified_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Resample positives and negatives separately so each replicate has both."""
    positives = np.flatnonzero(y == 1)
    negatives = np.flatnonzero(y == 0)
    return np.concatenate(
        (
            rng.choice(positives, size=len(positives), replace=True),
            rng.choice(negatives, size=len(negatives), replace=True),
        )
    )


def bootstrap_ci(
    y_true,
    scores,
    metric: Metric = average_precision_score,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap interval for a ranking metric (stratified by class)."""
    y, s = _validate(y_true, scores)
    if not 0 < confidence < 1 or n_resamples < 10:
        raise ValueError("Use 0 < confidence < 1 and at least 10 resamples.")
    rng = np.random.default_rng(seed)
    values = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = _stratified_indices(y, rng)
        values[i] = metric(y[idx], s[idx])
    alpha = (1 - confidence) / 2
    return {
        "estimate": float(metric(y, s)),
        "lower": float(np.quantile(values, alpha)),
        "upper": float(np.quantile(values, 1 - alpha)),
        "confidence": confidence,
        "n_resamples": n_resamples,
    }


def paired_bootstrap_difference(
    y_true,
    challenger_scores,
    champion_scores,
    metric: Metric = average_precision_score,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap the metric difference (challenger - champion) on the same rows."""
    y, a = _validate(y_true, challenger_scores)
    _, b = _validate(y, champion_scores)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = _stratified_indices(y, rng)
        diffs[i] = metric(y[idx], a[idx]) - metric(y[idx], b[idx])
    return {
        "difference": float(metric(y, a) - metric(y, b)),
        "lower_95": float(np.quantile(diffs, 0.025)),
        "upper_95": float(np.quantile(diffs, 0.975)),
        "probability_challenger_better": float(np.mean(diffs > 0)),
        "n_resamples": n_resamples,
    }


def alert_budget_metrics(y_true, scores, budgets=(50, 100, 250, 500)) -> list[dict]:
    """Precision/recall if analysts can only review the top-k scored transactions."""
    y, s = _validate(y_true, scores)
    order = np.argsort(-s, kind="stable")
    hits = np.cumsum(y[order])
    positives = int(y.sum())
    rows = []
    for k in budgets:
        k = int(min(k, len(y)))
        caught = int(hits[k - 1])
        rows.append(
            {
                "alerts_reviewed": k,
                "fraud_caught": caught,
                "precision_at_k": caught / k,
                "recall_at_k": caught / positives,
            }
        )
    return rows


def expected_calibration_error(y_true, probabilities, n_bins: int = 10) -> float:
    """Equal-mass (quantile) ECE; suits heavily skewed fraud probabilities."""
    y, p = _validate(y_true, probabilities)
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must lie in [0, 1].")
    order = np.argsort(p, kind="stable")
    error = 0.0
    for chunk in np.array_split(order, n_bins):
        if len(chunk):
            error += len(chunk) / len(p) * abs(p[chunk].mean() - y[chunk].mean())
    return float(error)


def ranking_metrics(y_true, scores) -> dict[str, float]:
    y, s = _validate(y_true, scores)
    return {
        "average_precision": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "prevalence": float(y.mean()),
    }
