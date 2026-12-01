"""Lightweight experiment tracking with an optional MLflow mirror.

Every run is appended to ``<root>/<experiment>/runs.jsonl`` so results are
reviewable in Git without a tracking server. If ``MLFLOW_TRACKING_URI`` is set
and ``mlflow`` is installed, the same params/metrics/tags are mirrored to MLflow.
"""

import json
import os
import subprocess
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


def _git_commit(cwd: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
            text=True, check=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _load_mlflow():
    if not os.getenv("MLFLOW_TRACKING_URI"):
        return None
    try:
        import mlflow
    except ImportError:
        return None
    return mlflow


class Run:
    def __init__(self, name: str, mlflow_module=None):
        self.record = {
            "run_id": uuid.uuid4().hex[:12],
            "name": name,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "params": {},
            "metrics": {},
            "tags": {},
        }
        self._mlflow = mlflow_module

    def log_params(self, params: dict):
        clean = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                 for k, v in params.items()}
        self.record["params"].update(clean)
        if self._mlflow:
            self._mlflow.log_params(clean)

    def log_metrics(self, metrics: dict):
        clean = {k: float(v) for k, v in metrics.items()}
        self.record["metrics"].update(clean)
        if self._mlflow:
            self._mlflow.log_metrics(clean)

    def set_tags(self, tags: dict):
        clean = {k: str(v) for k, v in tags.items()}
        self.record["tags"].update(clean)
        if self._mlflow:
            self._mlflow.set_tags(clean)


class ExperimentTracker:
    def __init__(self, root: Path, experiment: str):
        self.directory = Path(root) / experiment
        self.experiment = experiment
        self.log_path = self.directory / "runs.jsonl"
        self._mlflow = _load_mlflow()
        if self._mlflow:
            self._mlflow.set_experiment(experiment)

    @contextmanager
    def start_run(self, name: str):
        run = Run(name, self._mlflow)
        run.record["git_commit"] = _git_commit(self.directory.parent)
        started = time.perf_counter()
        context = self._mlflow.start_run(run_name=name) if self._mlflow else None
        try:
            if context is not None:
                context.__enter__()
            yield run
            run.record["status"] = "FINISHED"
        except BaseException:
            run.record["status"] = "FAILED"
            raise
        finally:
            run.record["duration_seconds"] = round(time.perf_counter() - started, 3)
            if context is not None:
                context.__exit__(None, None, None)
            self.directory.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(run.record, allow_nan=False) + "\n")

    def runs(self) -> list[dict]:
        if not self.log_path.exists():
            return []
        return [json.loads(line) for line in self.log_path.read_text("utf-8").splitlines()
                if line.strip()]
