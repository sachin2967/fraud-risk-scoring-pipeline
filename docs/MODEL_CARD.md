# Model card: card-fraud benchmark model

## Current serving model (v2)

- **Type:** LightGBM tuned with Optuna. It has 250 trees with 9 leaves and was selected
  by mean average precision over three expanding development folds inside the
  training period.
- **Output:** a raw score, a Platt-calibrated probability, an illustrative action
  label and the top-3 reason codes (exact TreeSHAP log-odds contributions).
- **Promotion:** the champion/challenger gate passed on validation. AP gain was
  +0.031 (95% CI +0.005 to +0.067), P(better) was 0.991 and p95 latency was 1.8 ms.
  Registry entry v2 is in `experiments/model_registry.json`. The v1 artifact is
  archived for rollback.
- **Test window:** AP 0.743 (95% CI 0.63–0.85). At the validation-selected threshold
  it caught 39 of 52 frauds with 10 false alerts (v1 had 46).
- Full protocol and limitations are in [MODEL_DEVELOPMENT.md](MODEL_DEVELOPMENT.md).
  The sections below describe the original v1 benchmark.

## v1 model details

- **Type:** standardized, class-weighted logistic regression (LightGBM was the
  alternative and scored lower on validation average precision).
- **Inputs:** 28 anonymized PCA components (`V1`-`V28`) and `Amount`. `Time` is not a feature.
- **Output:** an uncalibrated score in [0, 1] and an illustrative action label.
- **Artifact:** local joblib file, never committed; its SHA-256 is pinned in production mode.
- **Seed:** 42.

## Intended use

Studying evaluation design for extremely imbalanced, time-ordered fraud data, and
demonstrating auditable serving patterns (idempotency, durable decisions, delayed labels).

## Out-of-scope use

Approving, challenging or blocking real transactions; estimating INR losses or ROI;
inferring behavior of current card or UPI traffic.

## Data

ULB / Worldline credit-card dataset via OpenML 1597 v1: 284,807 transactions over two
days in September 2013, 492 fraud cases. Features are PCA-anonymized, the currency of
`Amount` is undocumented, and there are no account identifiers.

| Window | Rows | Fraud cases |
| --- | ---: | ---: |
| Train | 199,364 | 384 |
| Validation | 42,722 | 56 |
| Test | 42,721 | 52 |

## Evaluation

| Metric (test window) | Value |
| --- | ---: |
| Average precision | 0.708 (prevalence 0.00122) |
| ROC-AUC | 0.977 |
| Brier score (uncalibrated) | 0.0224 |
| Precision / recall / F1 at threshold | 0.459 / 0.750 / 0.569 |
| Confusion matrix | TN 42,623, FP 46, FN 13, TP 39 |
| Relative cost vs approve-all | 306 vs 1,040 |

The threshold and model were chosen on validation only. With 52 positive cases the
estimates carry wide uncertainty, which is not quantified here.

## Limitations and risks

- One short temporal split; no repeated-period validation.
- No account-disjoint evaluation, no device, merchant or geographic context.
- v1 scores are not calibrated probabilities. v2 adds a Platt-calibrated probability,
  but it is fitted on the same 2013 period and does not establish calibration on
  current traffic.
- Cost weights are assumptions, not measured operating costs.
- Dataset age and narrow collection window limit any claim about current traffic.
- Fairness and subgroup analysis is not possible with anonymized features.

## Operational evidence

Single-row in-process latency p95 was 1.43 ms (v1) and 1.8 ms including explanation (v2).
A 300-request local HTTP replay (one worker, four clients) with the writer queue and
connection reuse measured a median p95 of 42.1 ms over three runs and recovered state
after a forced restart (see
[PR #11](https://github.com/sachin2967/fraud-risk-scoring-pipeline/pull/11); an earlier
pre-queue replay measured 177.7 ms). These are single-machine measurements and not an SLA.
