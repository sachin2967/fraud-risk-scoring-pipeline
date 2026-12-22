# Model development v2: tuned, calibrated, explainable, gated

v1 picked a model by comparing two fixed configurations on one validation window.
v2 replaces that with a repeatable model-development loop: tune hyperparameters
across time, calibrate the scores, explain each one, put a number on the
uncertainty, and promote a model only when a pre-declared gate passes. Everything
below comes from `python scripts/train_v2.py --trials 40 --promote` and
[`model_v2_report.json`](../reports/model_v2_report.json).

## Protocol

```mermaid
flowchart LR
    A[Chronological split<br/>70 / 15 / 15] --> B[3 expanding dev folds<br/>inside train only]
    B --> C[Optuna TPE + median pruning<br/>40 LightGBM trials]
    B --> D[Baselines: LogReg,<br/>LightGBM v1 params]
    C & D --> E[Select by mean dev AP]
    E --> F[Refit on full train]
    F --> G[Validation half 1:<br/>Platt calibration]
    F --> H[Validation half 2:<br/>cost threshold]
    F --> I{Promotion gate<br/>vs serving champion}
    I -->|pass| J[(Registry: champion<br/>atomic swap + archive)]
    F --> K[Test window: scored once,<br/>bootstrap CIs]
```

| Step | What it guards against |
| --- | --- |
| Expanding development folds inside training | Tuning to one lucky validation window |
| Median pruning | Spending compute on trials that are clearly losing |
| Calibration and threshold on disjoint validation halves | Fitting the policy on the data that calibrated it |
| Gate on validation, never on test | Promoting a model because it looked good on test |
| Stratified bootstrap (1,000 resamples) | Treating a 52-fraud point estimate as exact |
| Artifact SHA-256 checked before promotion | Deploying a file that differs from the one evaluated |

## Results

### Candidate selection (mean AP over development folds)

| Candidate | Fold 1 | Fold 2 | Fold 3 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression (v1 serving family) | 0.683 | 0.847 | 0.687 | 0.739 |
| LightGBM, v1 hyperparameters | 0.744 | 0.828 | 0.701 | 0.758 |
| **LightGBM, Optuna-tuned** | 0.788 | 0.838 | 0.699 | **0.775** |

The tuned model is small: 250 trees, 9 leaves, `min_child_samples=152`, row and
column subsampling, and strong L2. Optuna chose `scale_pos_weight ≈ 1.34`, which
is close to unweighted, so the raw scores are already close to probabilities.
The Platt slope is 1.02, and calibration only nudges the Brier score
(0.000415 → 0.000411).

### Promotion gate (validation window, test untouched)

| Check | Result |
| --- | --- |
| Validation AP difference (challenger − champion) | **+0.031** (95% CI +0.005 to +0.067) |
| P(challenger better) from the paired bootstrap | **0.991** (bar: 0.80) |
| p95 latency, predict plus explanation, single row | **1.8 ms** (budget: 10 ms) |
| Decision | **Promoted** |

### Held-out test window (42,721 transactions, 52 frauds)

| Metric | v1 logistic regression | v2 tuned LightGBM |
| --- | ---: | ---: |
| Average precision (95% bootstrap CI) | 0.708 (0.584–0.854) | **0.743** (0.626–0.854) |
| ROC-AUC (95% CI) | 0.977 | 0.979 (0.963–0.992) |
| Fraud caught at the validation-selected threshold | 39 / 52 | 39 / 52 |
| **False alerts at that threshold** | 46 | **10** (−78%) |
| Precision at that threshold | 0.459 | **0.796** |
| Modeled relative cost (20:1), approve-all = 1,040 | 306 | **270** |

![Test outcomes at validation-selected thresholds](images/v2_operating_point.png)

**What this means:** v2 catches the same frauds as v1 and raises about a fifth as
many false alerts. In a review queue, that is the difference between analysts
spending most of their time on false positives and spending most of it on fraud.
The AP intervals overlap heavily, so the AP gain alone is not conclusive. The
gate decision rests on the validation comparison, and the false-alert reduction
is the most practically meaningful result.

![Precision-recall curves](images/v2_precision_recall.png)

### Alert-budget view (top-k transactions sent to review)

| Alerts reviewed | v1 frauds caught | v2 frauds caught |
| ---: | ---: | ---: |
| 50 | 38 | **39** |
| 100 | **40** | 39 |
| 250 | **42** | 40 |
| 500 | 42 | **44** |

The two models are within a case or two of each other at every budget. v2's
advantage is in the very top of the ranking, which is where a threshold-based
policy operates.

## Explanations and reason codes

Each score returned by `/api/score` now includes `reason_codes`: the top three
features pushing that transaction toward fraud, with their log-odds contributions.

* **LightGBM** uses exact TreeSHAP through LightGBM's built-in `pred_contrib`, so
  there is no extra dependency.
* **Logistic regression** uses coefficient × standardized value.
* The additivity check `sum(contributions) + base = model logit` holds to
  **4e-14** on 5,000 validation rows, and is unit-tested for both families.

Actual HTTP response for the first fraud in the held-out test window, scored by the
promoted model (some fields omitted):

```json
{
  "fraud_risk_score": 0.9878,
  "calibrated_fraud_probability": 0.9876,
  "decision": "REVIEW_OR_STEP_UP",
  "reason_codes": [
    {"feature": "V14", "value": -8.761, "log_odds_contribution": 4.762},
    {"feature": "V4",  "value":  3.602, "log_odds_contribution": 2.4051},
    {"feature": "V10", "value": -3.992, "log_odds_contribution": 2.1179}
  ],
  "model_latency_ms": 1.187
}
```

The first legitimate transaction in the same window scored 0.00005 and was
approved. Retrying either request returned the original `prediction_id` from the
durable ledger.

![Global importance](images/v2_feature_importance.png)

V1 to V28 are anonymized PCA components. Reason codes therefore identify
components, not business causes such as merchant or device. With raw features,
the same mechanism would produce reasons an analyst could act on.

## Experiment tracking and registry

* Every candidate run is appended to
  [`experiments/fraud-model-v2/runs.jsonl`](../experiments/fraud-model-v2/runs.jsonl)
  with its parameters, per-fold metrics, git commit, status, and duration. If
  `MLFLOW_TRACKING_URI` is set and `mlflow` is installed, the same calls are
  mirrored to MLflow.
* [`experiments/model_registry.json`](../experiments/model_registry.json) lists
  every model with its artifact SHA-256, dataset checksum, parameters, gate
  evidence, and stage (`candidate`, `champion`, or `archived`).
* `scripts/promote_model.py` deploys only a gate-approved model whose file hash
  matches the registry. It archives the previous serving model under
  `models/archive/` for rollback and swaps the file atomically.

```bash
python scripts/train_v2.py --trials 40             # train, evaluate, register
python scripts/promote_model.py --list             # inspect registry
python scripts/promote_model.py --version 2        # deploy if the gate passed
python scripts/export_monitoring_reference.py      # re-pair the drift reference
```

## Limitations

* Earlier reports already inspected the test window. These test numbers are a
  re-evaluation on a known window, not a fresh external validation. The
  promotion decision deliberately uses validation data only.
* The data covers two days in 2013 and only 52 test frauds. The bootstrap
  resamples rows and ignores temporal dependence, so it probably understates
  uncertainty.
* The calibration was fitted on the same period it was tested on. It does not
  show calibration on current traffic.
* The cost weights are illustrative relative units, not measured INR losses.
