"""Run an authenticated local HTTP replay and restart/recovery experiment.

Uses a deterministic synthetic fixture by default, or an operator-trained
model and checksum-verified historical data. It starts only
its own loopback servers, keeps disposable state in a temporary directory, and never
calls a payment gateway, cloud service, or LLM provider. Not a cloud/SLA benchmark.
"""

import argparse
import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FRAUD = Path(__file__).resolve().parents[1]
MONITOR = FRAUD.parent / "model-monitoring-drift-platform"


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def request(base, route, key, payload=None, *, include_timing=False):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        base + route,
        data=body,
        headers={"X-API-Key": key, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        body = json.load(response)
        if not include_timing:
            return body
        return body, {
            name.strip(): float(value)
            for entry in response.headers.get("Server-Timing", "").split(",")
            if entry
            for name, value in (entry.split(";dur=", 1),)
        }


def read_artifact_pair(model_path, reference_path):
    model = model_path.read_bytes()
    reference = reference_path.read_bytes()
    model_version = hashlib.sha256(model).hexdigest()
    metadata = json.loads(reference)
    if not isinstance(metadata, dict) or metadata.get("model_version") != model_version:
        raise ValueError(
            "Monitoring reference does not match the model SHA-256. "
            "Export a reference for this exact artifact before replay."
        )
    return model, reference, model_version, hashlib.sha256(reference).hexdigest()


def revision(directory):
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=directory, text=True
    ).strip()


def latency_percentiles(values):
    ordered = sorted(values)
    return {
        name: ordered[int(fraction * (len(ordered) - 1))]
        for name, fraction in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99))
    }


def summarize_server_timing(samples):
    timings = defaultdict(list)
    for sample in samples:
        for phase, value in sample.items():
            timings[phase].append(value)
    return {
        phase: {"samples": len(values), **latency_percentiles(values)}
        for phase, values in sorted(timings.items())
    }


def synthetic_inputs(rows):
    """Fit a tiny model and export a separate reference for a local contract check."""
    from io import BytesIO

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(1597)
    features = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    frame = pd.DataFrame(rng.normal(size=(500 + rows, len(features))), columns=features)
    frame["Amount"] = rng.uniform(1, 150, size=len(frame))
    labels = (frame["V1"] + 0.25 * frame["V2"] > 0.6).astype(int)
    training = frame.iloc[:500]
    model = LogisticRegression(max_iter=1000).fit(training, labels.iloc[:500])
    buffer = BytesIO()
    joblib.dump(
        {
            "model": model,
            "feature_names": features,
            "threshold": 0.5,
            "dataset_id": "synthetic-handoff",
            "dataset_version": 1,
            "model_name": "fixture_logistic_regression",
        },
        buffer,
    )
    artifact = buffer.getvalue()
    snapshot = {
        "schema_version": "fraud-reference-v1",
        "feature_version": "ulb-pca-v1",
        "model_version": hashlib.sha256(artifact).hexdigest(),
        "feature_names": features,
        "threshold": 0.5,
        "source": "Synthetic contract fixture, seed 1597",
        "records": training.to_numpy().tolist(),
        "scores": model.predict_proba(training)[:, 1].tolist(),
    }
    events = frame.assign(Class=labels).iloc[500:].to_dict("records")
    return artifact, json.dumps(snapshot, allow_nan=False).encode(), events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", type=int, default=300, choices=range(25, 1001), metavar="25..1000"
    )
    parser.add_argument(
        "--concurrency", type=int, default=4, choices=range(1, 9), metavar="1..8"
    )
    parser.add_argument("--output", type=Path, default=Path("handoff-report.json"))
    parser.add_argument("--fraud-checkout", type=Path, default=FRAUD)
    parser.add_argument("--data-dir", type=Path, default=FRAUD / "data")
    parser.add_argument("--model", type=Path, help="Use a historical serving artifact.")
    parser.add_argument(
        "--reference", type=Path, help="Reference for the supplied artifact."
    )
    parser.add_argument("--monitor-checkout", type=Path, default=MONITOR)
    args = parser.parse_args()
    monitor_checkout = args.monitor_checkout.resolve()
    fraud_checkout = args.fraud_checkout.resolve()
    if (args.model is None) != (args.reference is None):
        parser.error("--model and --reference must be supplied together.")
    if args.model is None:
        model, reference, records = synthetic_inputs(args.rows)
        model_version = hashlib.sha256(model).hexdigest()
        reference_version = hashlib.sha256(reference).hexdigest()
        source = "synthetic_contract_fixture"
    else:
        try:
            model, reference, model_version, reference_version = read_artifact_pair(
                args.model, args.reference
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        data_dir = args.data_dir.resolve()
        if not (data_dir / "raw/openml_1597_creditcard.parquet").is_file():
            parser.error("Prepare the cached OpenML benchmark data before replay.")
        os.environ["FRAUD_DATA_DIR"] = str(data_dir)
        from scripts.evaluate_openml_benchmark import (
            chronological_split,
            load_public_dataset,
        )

        _, _, test = chronological_split(load_public_dataset())
        records = test.iloc[: args.rows].to_dict("records")
        source = "historical_openml_test_replay"
    checkout_revisions = {
        "fraud": revision(fraud_checkout),
        "monitor": revision(monitor_checkout),
    }
    key = secrets.token_urlsafe(40)
    processes = []
    logs = []
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with tempfile.TemporaryDirectory(prefix="fraud-pilot-") as temporary:
        state = Path(temporary)
        model_snapshot = state / "fraud_model.joblib"
        reference_snapshot = state / "fraud_reference.json"
        model_snapshot.write_bytes(model)
        reference_snapshot.write_bytes(reference)
        environment = {
            **os.environ,
            "APP_ENV": "production",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "FRAUD_API_KEY": key,
            "DRIFT_API_KEY": key,
            "FRAUD_MODEL_PATH": str(model_snapshot),
            "FRAUD_MODEL_SHA256": model_version,
            "FRAUD_SERVER_TIMING": "1",
            "FRAUD_STATE_PATH": str(state / "decisions.sqlite3"),
            "DRIFT_STATE_PATH": str(state / "reports.sqlite3"),
            "FRAUD_REFERENCE_PATH": str(reference_snapshot),
            "FRAUD_REFERENCE_SHA256": reference_version,
        }

        def start(directory, port):
            output = (state / f"server-{len(logs)}.log").open("w", encoding="utf-8")
            logs.append(output)
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "api.app:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--no-access-log",
                ],
                cwd=directory,
                env=environment,
                stdout=output,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )
            processes.append(process)
            base = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        Path(output.name).read_text(encoding="utf-8", errors="replace")
                    )
                try:
                    request(base, "/ready", key)
                    return process, base
                except (OSError, urllib.error.HTTPError):
                    time.sleep(0.2)
            log_text = Path(output.name).read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(
                f"{directory.name} did not become ready in 60 seconds.\n{log_text}"
            )

        try:
            fraud_port = free_port()
            fraud_process, fraud_base = start(fraud_checkout, fraud_port)
            _, monitor_base = start(monitor_checkout, free_port())
            payloads = [
                {
                    "transaction_id": f"{source}-{i}",
                    "amount": row["Amount"],
                    "pca_features": [row[f"V{j}"] for j in range(1, 29)],
                }
                for i, row in enumerate(records)
            ]

            def score(payload):
                started = time.perf_counter()
                result, timing = request(
                    fraud_base, "/api/score", key, payload, include_timing=True
                )
                return result, (time.perf_counter() - started) * 1000, timing

            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                scored = list(pool.map(score, payloads))
            elapsed = time.perf_counter() - started
            first = scored[0][0]
            if request(fraud_base, "/api/score", key, payloads[0]) != first:
                raise RuntimeError("Retry changed the original decision.")
            before_labels = request(
                fraud_base, f"/api/predictions?limit={args.rows}", key
            )
            early_report = request(
                monitor_base, "/api/monitor/fraud-window", key, before_labels
            )
            for (prediction, _, _), record in zip(scored, records, strict=True):
                request(
                    fraud_base,
                    f"/api/predictions/{prediction['prediction_id']}/label",
                    key,
                    {
                        "label": int(record["Class"]),
                        "source": source,
                    },
                )
            exported = request(fraud_base, f"/api/predictions?limit={args.rows}", key)
            report = request(monitor_base, "/api/monitor/fraud-window", key, exported)
            if any(
                response["model_version"] != model_version for response, _, _ in scored
            ) or any(
                window["model_version"] != model_version
                or window["reference_version"] != reference_version
                for window in (early_report, report)
            ):
                raise RuntimeError(
                    "Replay services reported unexpected artifact versions."
                )
            early_count = early_report["label_performance"]["labeled_rows"]
            late_count = report["label_performance"]["labeled_rows"]
            if (early_count, late_count) != (0, len(scored)):
                raise RuntimeError(
                    f"Unexpected label coverage: {early_count} before attachment, "
                    f"{late_count} after attachment, {len(scored)} decisions."
                )
            # Terminate our own process without graceful app shutdown, then reopen
            # the durable database through a new process using the same state path.
            fraud_process.kill()
            fraud_process.wait(timeout=10)
            _, fraud_base = start(fraud_checkout, fraud_port)
            if request(fraud_base, "/api/score", key, payloads[0]) != first:
                raise RuntimeError("Retry changed the original decision.")
            after_restart = request(
                fraud_base, f"/api/predictions?limit={args.rows}", key
            )
            if after_restart["events"] != exported["events"]:
                raise RuntimeError("Decisions or labels changed after restart.")
            saved = request(monitor_base, f"/api/reports/{report['report_id']}", key)
            if saved != report:
                raise RuntimeError("The stored monitoring report changed.")
            import platform

            result = {
                "scope": f"local authenticated HTTP; {source}; temporary single-host SQLite state",
                "python": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor(),
                "rows": args.rows,
                "concurrency": args.concurrency,
                "elapsed_seconds": elapsed,
                "successful_requests": len(scored),
                "failed_requests": 0,
                "achieved_requests_per_second": args.rows / elapsed,
                "latency_ms": latency_percentiles(latency for _, latency, _ in scored),
                "model_call_latency_ms": latency_percentiles(
                    response["model_latency_ms"] for response, _, _ in scored
                ),
                "server_timing_ms": summarize_server_timing(
                    timing for _, _, timing in scored
                ),
                "retry_preserved": True,
                "process_restart_preserved_predictions_and_labels": True,
                "checkout_revisions": checkout_revisions,
                "model_version": model_version,
                "reference_version": reference_version,
                "calibrated_responses": sum(
                    response.get("calibrated_fraud_probability") is not None
                    for response, _, _ in scored
                ),
                "responses_with_reason_codes": sum(
                    bool(response.get("reason_codes")) for response, _, _ in scored
                ),
                "monitor_before_labels": {
                    "as_of": early_report["as_of"],
                    "label_performance": early_report["label_performance"],
                },
                "monitor_after_labels": {
                    "as_of": report["as_of"],
                    "label_performance": report["label_performance"],
                },
                "monitor_report": report,
                "limitations": [
                    "No cold-start request, cloud network, sustained saturation, or availability/SLA conclusion.",
                    "Closed-loop concurrency experiment; not a fixed-arrival-rate load test.",
                    "Labels were attached immediately after scoring to exercise label transport.",
                    "Independent receipt-ordered decisions; no account IDs or behavioral features exist in the source dataset.",
                ],
            }
            args.output.write_text(
                json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
            )
            print(
                json.dumps(
                    {
                        key: value
                        for key, value in result.items()
                        if key != "monitor_report"
                    },
                    indent=2,
                )
            )
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=10)
            for output in logs:
                output.close()


if __name__ == "__main__":
    main()
