"""File-based model registry with a champion/challenger promotion gate.

The registry is a JSON document listing every trained candidate (hash, params,
metrics, data checksum). Only a challenger that passes the gate on validation data
becomes champion; the test window never influences promotion.
"""

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from src.modeling.evaluation import paired_bootstrap_difference


def promotion_gate(
    y_validation,
    challenger_scores,
    champion_scores,
    *,
    challenger_latency_p95_ms: float,
    min_probability_better: float = 0.80,
    max_latency_p95_ms: float = 10.0,
    n_resamples: int = 1000,
) -> dict:
    """Promote only if the challenger is likely better on validation AP and fast enough."""
    comparison = paired_bootstrap_difference(
        np.asarray(y_validation), challenger_scores, champion_scores,
        n_resamples=n_resamples,
    )
    checks = {
        "validation_ap_improves": comparison["difference"] > 0,
        "probability_better_meets_bar": (
            comparison["probability_challenger_better"] >= min_probability_better
        ),
        "latency_within_budget": challenger_latency_p95_ms <= max_latency_p95_ms,
    }
    return {
        "promote": all(checks.values()),
        "checks": checks,
        "comparison": comparison,
        "criteria": {
            "min_probability_better": min_probability_better,
            "max_latency_p95_ms": max_latency_p95_ms,
        },
    }


class ModelRegistry:
    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {"schema_version": "fraud-registry-v1", "champion": None, "models": []}

    def _save(self, document: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", "utf-8")
        tmp.replace(self.path)

    def register(self, entry: dict) -> int:
        document = self.load()
        version = 1 + max((m["version"] for m in document["models"]), default=0)
        document["models"].append(
            {"version": version,
             "registered_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "stage": "candidate", **entry}
        )
        self._save(document)
        return version

    def promote(self, version: int, reason: dict):
        document = self.load()
        found = False
        for model in document["models"]:
            if model["version"] == version:
                model["stage"] = "champion"
                model["promotion"] = reason
                found = True
            elif model["stage"] == "champion":
                model["stage"] = "archived"
        if not found:
            raise KeyError(f"Unknown model version {version}")
        document["champion"] = version
        self._save(document)

    def champion(self) -> dict | None:
        document = self.load()
        return next((m for m in document["models"]
                     if m["version"] == document["champion"]), None)

    def get(self, version: int) -> dict:
        for model in self.load()["models"]:
            if model["version"] == version:
                return model
        raise KeyError(f"Unknown model version {version}")


def promote_artifact(
    registry: ModelRegistry, version: int, artifact_path: Path, serving_path: Path
) -> Path | None:
    """Deploy a registered, gate-approved artifact to the serving path.

    Refuses if the gate did not pass or the file on disk is not the registered
    artifact. The previous serving file is archived by hash for rollback; the
    archive path is returned (None if nothing was being served).
    """
    entry = registry.get(version)
    if not entry.get("validation_gate", {}).get("promote"):
        raise PermissionError(f"Model {version} did not pass the promotion gate.")
    artifact_path, serving_path = Path(artifact_path), Path(serving_path)
    if _sha256(artifact_path) != entry["artifact_sha256"]:
        raise ValueError("Artifact on disk does not match the registered SHA-256.")
    archived = None
    if serving_path.exists():
        archive_dir = serving_path.parent / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        archived = archive_dir / f"{_sha256(serving_path)[:16]}.joblib"
        shutil.copy2(serving_path, archived)
    tmp = serving_path.with_suffix(".promoting")
    shutil.copy2(artifact_path, tmp)
    tmp.replace(serving_path)  # atomic swap on the same filesystem
    rollback = archived.relative_to(serving_path.parent).as_posix() if archived else None
    registry.promote(version, {"gate": entry["validation_gate"]["checks"],
                               "rollback_artifact": rollback})
    return archived


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
