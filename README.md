# Card Fraud Risk Scoring Pipeline

[![CI](https://github.com/sachin2967/fraud-risk-scoring-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/sachin2967/fraud-risk-scoring-pipeline/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A reproducible fraud-modeling project on the public ULB / Worldline card-fraud dataset
(OpenML 1597), plus a small serving layer that treats scoring as an auditable,
restart-safe decision process rather than a stateless function.

**At a glance**

| | |
| --- | --- |
| **Problem** | Rank card transactions for fraud review and serve decisions that stay correct through retries, restarts and late-arriving labels |
| **Result** | Tuned LightGBM reached **0.743 average precision** vs 0.708 for logistic regression at 0.12% fraud prevalence, cutting false positives from 46 to 10 at the same 39 frauds caught. Local scoring API: **42.1 ms median p95** over three replays |
| **Engineering** | Chronological split, Optuna tuning on expanding folds, Platt calibration, SHAP reason codes, idempotent FastAPI scoring with a durable SQLite ledger, delayed-label attribution and monitoring exports |
| **Stack** | Python · LightGBM · scikit-learn · FastAPI · SQLite · Streamlit · Docker · GitHub Actions |

> **Scope.** This is a real-data research benchmark and a single-host serving pilot,
> not a production fraud service. The data is two days of anonymized 2013 transactions.
> Nothing here validates current payment behavior, INR losses or live authorization.
>
> **Try it locally:** follow the [Quickstart](#quickstart), including the Docker and
> dashboard-scoring steps, and view the [dashboard preview](docs/images/fraud-scoring-demo.png).
> No public payment API or hosted fraud-scoring service is provided.

## Start here: the notebook

[**`notebooks/fraud_walkthrough.ipynb`**](notebooks/fraud_walkthrough.ipynb) builds the model step by step, in plain language:

time-based split → logistic regression → LightGBM → tuning → cost-based threshold →
final test → bootstrap → calibration → SHAP reasons.

Outputs are saved, so it reads on GitHub without running anything. Its last cell checks
every key number against the recorded results. The rest of this repository is the
production version of the same logic: tested modules, an API and a dashboard.

<details><summary>Run it yourself</summary>

```bash
pip install -r requirements.txt jupyter
python scripts/evaluate_openml_benchmark.py   # downloads the data (about 70 MB)
jupyter lab notebooks/fraud_walkthrough.ipynb
```

</details>

## Highlights

- **Model development v2 ([write-up](docs/MODEL_DEVELOPMENT.md)):** LightGBM is tuned with
  Optuna across expanding time-series folds. Scores are Platt-calibrated, and each one
  comes with exact TreeSHAP reason codes. Metrics carry bootstrap confidence intervals.
  A champion/challenger gate decides promotion on validation data only. Compared with
  v1 on the held-out window, v2 catches the **same 39 of 52 frauds with 10 false alerts
  instead of 46 (−78%)**.
- **Experiment tracking and model registry:** every run is logged with params, fold
  metrics and git commit, and can be mirrored to MLflow. The registry pins artifact
  hashes, and promotion swaps the file atomically while archiving the previous model
  for rollback.
- **Leakage-aware evaluation:** chronological 70/15/15 split; `Time` is used only for
  ordering; model and threshold are chosen on validation, and the test window is
  touched once.
- **Honest metrics for a 0.12% base rate:** average precision is reported against
  prevalence, alongside ROC-AUC, Brier score and a confusion matrix.
- **Durable decisions:** every score is committed to a SQLite ledger before the API
  acknowledges it. Retries with the same ID and payload return the original decision;
  reusing an ID with a different payload returns `409`.
- **Delayed labels:** labels are attached later with a declared source, and bounded
  exports feed downstream monitoring (see
  [model-monitoring-drift-platform](https://github.com/sachin2967/model-monitoring-drift-platform)).
- **Safe-by-default operations:** production mode requires an operator key, a trusted
  model SHA-256 and persistent state; request bodies are capped; the container runs
  as non-root.

## Results

Held-out test window: 42,721 transactions, 52 fraud cases (prevalence 0.122%).

### v2 serving model (tuned LightGBM, promoted by the gate)

| Metric | v1 LogReg | **v2 LightGBM** |
| --- | ---: | ---: |
| Mean AP over 3 development folds (selection metric) | 0.739 | **0.775** |
| Validation AP gain vs champion (paired bootstrap 95% CI) | — | +0.031 (+0.005, +0.067) |
| Test average precision (95% bootstrap CI) | 0.708 (0.58–0.85) | **0.743** (0.63–0.85) |
| Fraud caught at the validation-selected threshold | 39 / 52 | 39 / 52 |
| False alerts at that threshold | 46 | **10** |
| Precision at that threshold | 0.459 | **0.796** |
| Modeled relative cost (20:1), approve-all = 1,040 | 306 | **270** |
| p95 in-process latency including explanation | — | 1.8 ms |

![Test outcomes at validation-selected thresholds](docs/images/v2_operating_point.png)

The AP intervals overlap, so promotion rests on the validation gate. The main
practical gain is far fewer false alerts at the same recall. The test window was
inspected in earlier reports, so these test figures are a re-evaluation, not a fresh
validation. The protocol, alert-budget table, calibration and reason codes are in
[docs/MODEL_DEVELOPMENT.md](docs/MODEL_DEVELOPMENT.md).

### v1 benchmark (original single-split protocol)

| Metric | Value |
| --- | ---: |
| Selected model | Standardized, class-weighted logistic regression |
| Validation average precision (LogReg / LightGBM) | 0.840 / 0.821 |
| Test average precision (prevalence baseline 0.00122) | **0.708** |
| Test ROC-AUC | **0.977** |
| Recall at validation-selected threshold | 0.750 (39 TP, 13 FN) |
| Precision at validation-selected threshold | 0.459 (46 FP) |
| Modeled relative cost (20:1 FN:FP) vs approve-all | 306 vs 1,040 |
| In-process single-row latency p95 (100 warmed calls) | 1.43 ms |

Caveats that matter: scores are **uncalibrated** ranking scores, the 20:1 cost ratio is
an assumption (not measured INR cost), and one chronological split cannot quantify
temporal variability. Full details are in the [model card](docs/MODEL_CARD.md).

**Matched HTTP replay.** Reusing the SQLite writer reduced the median of three
HTTP p95 measurements from **57.3 to 42.1 ms** compared with the queue alone.
Each run used one local worker, four concurrent clients and 300 historical
transactions. All six runs preserved retry identity, decisions and labels
through a forced restart. All three writer-reuse runs met the local 50 ms
target. See the [matched replay](https://github.com/sachin2967/fraud-risk-scoring-pipeline/pull/11)
for throughput and timing by phase.


### Exploratory stability and calibration

The study selects a candidate on expanding windows inside the original training
period. It uses separate chronological windows for calibration and policy selection.
The test window has been inspected before, so this comparison is exploratory.

The selected candidate was `lgbm_7`. These results do not change the
serving artifact or the benchmark above.

| Test scores | Average precision | ROC-AUC | Brier score |
| --- | ---: | ---: | ---: |
| Raw | 0.7568 | 0.9788 | 0.006664 |
| Sigmoid calibration | 0.7568 | 0.9788 | 0.000424 |

The [study report](reports/stability_benchmark_report.json) includes fold results, the
calibration and policy boundaries, and illustrative cost sensitivity. This short
historical series cannot establish current fraud calibration or operating costs.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/evaluate_stability.py
```

## Architecture

```mermaid
flowchart LR
    A[OpenML 1597 Parquet<br/>MD5-verified] --> B[Chronological split<br/>70 / 15 / 15]
    B --> C[v1 champion<br/>LogReg vs LightGBM on validation AP]
    B --> V[v2 challenger<br/>Optuna LightGBM on expanding folds<br/>Platt calibration, TreeSHAP]
    C --> D[Threshold on validation<br/>20:1 relative cost]
    V --> D
    D --> R{Promotion gate<br/>validation only}
    R --> E[(Registry + artifact<br/>SHA-256 pinned)]
    E --> F[FastAPI /api/score]
    F --> G[(SQLite decision ledger)]
    G --> H[Labels API]
    G --> I[Monitoring export]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the request lifecycle and failure
behavior.

## Quickstart

Requires Python 3.11.

```bash
git clone https://github.com/sachin2967/fraud-risk-scoring-pipeline.git
cd fraud-risk-scoring-pipeline
python -m venv .venv && source .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
make train        # downloads the pinned dataset, trains, writes report + model
make train-v2     # Optuna tuning, calibration, gate, registry, promote (~4 min)
make api          # http://127.0.0.1:8000/docs
make dashboard    # Streamlit cockpit, in a second terminal
make test         # lint and tests
```

Without `make` (for example on Windows), run the commands from the [Makefile](Makefile)
directly:

```bash
python scripts/evaluate_openml_benchmark.py
python scripts/train_v2.py --trials 40 --promote
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
python -m streamlit run streamlit_app/app.py
python -m ruff check . && python -m pytest -q
```

The first training run downloads the public dataset and verifies its checksum. To work
offline, place the matching file at `data/raw/openml_1597_creditcard.parquet`. The raw
data and the trained model are not committed.

### Docker

```bash
docker compose up --build
```

A one-shot training service builds the model into a named volume; the API and dashboard
bind to loopback (`8010` and `8510` by default).

### Dashboard scoring

Keep FastAPI running while using Streamlit. Set `FRAUD_API_URL` if the API is
running on a different address, and provide the same `FRAUD_API_KEY` to the
Streamlit server when authentication is enabled.

![Streamlit dashboard showing the durable scoring API's score and demo action](docs/images/fraud-scoring-demo.png)

The dashboard sends scoring requests to FastAPI. A successful response includes
the prediction ID from the durable ledger. The screenshot uses a held-out
historical transaction with its amount, PCA features, and prediction ID masked.

### Score a transaction

```bash
curl -s -X POST http://127.0.0.1:8000/api/score \
  -H 'Content-Type: application/json' -H "X-API-Key: $FRAUD_API_KEY" \
  -d '{"transaction_id":"txn-001","pca_features":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"amount":42.5}'
```

The response contains the raw model score, an illustrative action label and, with the
v2 artifact, a `calibrated_fraud_probability` and top-3 `reason_codes` (log-odds
contributions). It is not a transaction authorization.

## API

| Route | Purpose |
| --- | --- |
| `GET /live` | Process liveness |
| `GET /ready`, `/health` | Model, configuration and storage checks |
| `POST /api/score` | Score and durably record a decision (idempotent per ID and payload) |
| `POST /api/predictions/{id}/label` | Attach a later label with a declared source |
| `GET /api/predictions` | Bounded, cursor-paginated export for monitoring |
| `GET /api/benchmark` | Benchmark report |

## Operations

`APP_ENV=production` requires `FRAUD_API_KEY` (32+ characters), an absolute persistent
`FRAUD_STATE_PATH` and a trusted `FRAUD_MODEL_SHA256`. Non-health routes require
`X-API-Key`. Failed inference or storage returns `503` and callers may safely retry the
same ID and payload. Backups, restore and rollback are covered in
[docs/OPERATIONS.md](docs/OPERATIONS.md); `.env.example` lists the variables.

Export a training-only reference for drift monitoring with
`python scripts/export_monitoring_reference.py`.

### Replay the fraud-to-monitoring handoff

Use Python 3.11 and a sibling checkout of the monitoring repository at
`19d658b3432ebd2a330a1298ea513c29e327bc6e` (or pass `--monitor-checkout`).
Install both sets of requirements with this repository's constraints before
running the one-command synthetic contract check:

```bash
python -m pip install -c constraints.txt -r requirements.txt -r ../model-monitoring-drift-platform/requirements.txt
python -m scripts.replay_monitoring_handoff --output handoff-report.json
```

The replay creates a deterministic synthetic model and reference, opens two
loopback-only services in disposable directories, and checks retry identity,
label visibility and forced restart recovery. Results describe the local
integration only. To replay the checksum-pinned OpenML experiment, generate
the benchmark and training-only reference first, then pass the artifact with
`--model` and its paired reference with `--reference`. A historical replay
requires the checksum-verified dataset in the local cache.
The monitor's [synthetic delay experiment](https://github.com/sachin2967/model-monitoring-drift-platform#delayed-label-replay)
demonstrates how concept drift can surface after labels mature even if input
and score distributions stay stable.


## Repository layout

| Path | Responsibility |
| --- | --- |
| `notebooks/` | The method, step by step |
| `reports/` | Recorded results as JSON |
| `scripts/evaluate_openml_benchmark.py` | Download, split, train, select, evaluate, write report |
| `scripts/train_v2.py` | Optuna tuning on time-series folds, calibration, gate, registry, plots |
| `scripts/promote_model.py` | Hash-checked, gate-checked promotion with rollback archive |
| `src/modeling/` | Bootstrap CIs, alert budgets, calibration, TreeSHAP reason codes, tracking, registry |
| `experiments/` | Run log (`runs.jsonl`) and model registry |
| `src/serving/` | HTTP boundary and SQLite decision store |
| `api/app.py` | FastAPI application |
| `streamlit_app/` | Demonstration dashboard |
| `archive/synthetic_v0/` | First synthetic version, not used by the app |
| `tests/` | Split boundaries, selection, API and dashboard contracts, retries, conflicts, failures, backup |
| `docs/` | Architecture, model card, operations |

## Limitations and responsible use

- The data is historical and narrow; it cannot establish current performance.
- Reason codes are exact, but they name anonymized PCA components, not business causes.
  There are no account, device, merchant or geography signals, so account-disjoint
  evaluation is impossible.
- One short temporal split cannot show stability across periods or attack campaigns.
- Cost weights are illustrative; replace them with measured costs and review capacity
  before choosing any operating threshold.
- Do not use these scores to approve, challenge or block real customers. Real use needs
  representative licensed data, calibration, human review, load and security testing,
  and formal risk governance.
- No UPI data or rules are included.

## Related projects

[Model monitoring](https://github.com/sachin2967/model-monitoring-drift-platform) ·
[Seller quality intelligence](https://github.com/sachin2967/seller-quality-intelligence) ·
[ADK commerce analyst](https://github.com/sachin2967/google-adk-multi-agent-analyst) ·
[LeetCode mentor](https://github.com/sachin2967/leetcode-knowledge-system)

## License

MIT. The dataset is third-party; follow the terms on its
[OpenML record](https://www.openml.org/d/1597).
