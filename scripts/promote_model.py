"""Promote a registered, gate-approved model to the serving path (or roll back).

    python scripts/promote_model.py                  # promote latest candidate
    python scripts/promote_model.py --version 2
    python scripts/promote_model.py --list

After promotion, restart the API and re-export the monitoring reference:
    python scripts/export_monitoring_reference.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_openml_benchmark import MODEL_PATH
from src.modeling.registry import ModelRegistry, promote_artifact

REGISTRY_PATH = (
    Path(os.getenv("FRAUD_EXPERIMENT_DIR", ROOT / "experiments")) / "model_registry.json"
)
V2_MODEL_PATH = MODEL_PATH.with_name("fraud_model_v2.joblib")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", type=int)
    parser.add_argument("--artifact", type=Path, default=V2_MODEL_PATH)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    registry = ModelRegistry(REGISTRY_PATH)
    document = registry.load()
    if args.list:
        for model in document["models"]:
            gate = model.get("validation_gate", {}).get("promote")
            print(f"v{model['version']:<3} {model['stage']:<10} gate={gate!s:<5} "
                  f"{model['name']}  sha={model['artifact_sha256'][:12]}")
        return
    candidates = [m for m in document["models"] if m["stage"] == "candidate"]
    version = args.version or (candidates[-1]["version"] if candidates else None)
    if version is None:
        sys.exit("No candidate model to promote.")
    archived = promote_artifact(registry, version, args.artifact, MODEL_PATH)
    print(json.dumps({"promoted_version": version, "serving_path": str(MODEL_PATH),
                      "rollback_artifact": str(archived) if archived else None}, indent=2))


if __name__ == "__main__":
    main()
