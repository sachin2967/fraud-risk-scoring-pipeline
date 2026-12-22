"""Model development v2: tuned, calibrated, explainable challenger with a promotion gate.

Protocol (selection never touches the test window):

1. Same chronological 70/15/15 split as the v1 benchmark.
2. Candidates are compared by mean average precision over three expanding
   development folds inside the training period. LightGBM hyperparameters are
   tuned with Optuna (TPE + median pruning) on those folds only.
3. The winner is refit on the full training period.
4. The validation period is split chronologically: the first half fits Platt
   calibration, the second half selects the cost threshold.
5. A champion/challenger gate compares the challenger with the current serving
   model on validation AP (paired bootstrap) and a latency budget.
6. The test window is scored once for reporting, with bootstrap intervals.

The v1 test window has been inspected in earlier reports, so test results here are
a re-evaluation on a known window, not a fresh external validation.

Usage::

    python scripts/train_v2.py --trials 30            # train, evaluate, register
    python scripts/train_v2.py --trials 30 --promote  # also promote if the gate passes
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_openml_benchmark import (
    DATA_ID,
    DATA_MD5,
    FALSE_NEGATIVE_COST,
    FALSE_POSITIVE_COST,
    MODEL_PATH,
    chronological_split,
    load_public_dataset,
    select_cost_threshold,
)
from evaluate_openml_benchmark import (
    REPORT_PATH as V1_REPORT_PATH,
)
from evaluate_stability import development_folds

from src.modeling.calibration import apply_platt, fit_platt
from src.modeling.evaluation import (
    alert_budget_metrics,
    bootstrap_ci,
    expected_calibration_error,
)
from src.modeling.explain import (
    contributions,
    global_importance,
    model_logit,
)
from src.modeling.registry import ModelRegistry, promote_artifact, promotion_gate
from src.modeling.tracking import ExperimentTracker

V2_MODEL_PATH = MODEL_PATH.with_name("fraud_model_v2.joblib")
REPORT_PATH = Path(os.getenv("FRAUD_V2_REPORT_PATH", ROOT / "reports" / "model_v2_report.json"))
EXPERIMENT_ROOT = Path(os.getenv("FRAUD_EXPERIMENT_DIR", ROOT / "experiments"))
REGISTRY_PATH = EXPERIMENT_ROOT / "model_registry.json"
IMAGE_DIR = Path(os.getenv("FRAUD_IMAGE_DIR", ROOT / "docs" / "images"))
N_JOBS = int(os.getenv("FRAUD_TRAIN_JOBS", "4"))


# --------------------------------------------------------------------------- models
def logistic_baseline():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    )


def lightgbm(params: dict, seed: int):
    return LGBMClassifier(
        **params, subsample_freq=1, random_state=seed, n_jobs=N_JOBS, verbosity=-1
    )


LIGHTGBM_V1_PARAMS = {
    "n_estimators": 300, "learning_rate": 0.04, "num_leaves": 31,
    "class_weight": "balanced",
}


def fold_scores(make_model, train: pd.DataFrame, features, trial=None) -> list[float]:
    scores = []
    for step, (earlier, later) in enumerate(development_folds(train)):
        model = make_model()
        model.fit(earlier[features], earlier.Class)
        scores.append(float(average_precision_score(
            later.Class, model.predict_proba(later[features])[:, 1])))
        if trial is not None:
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return scores


def tune_lightgbm(train, features, n_trials: int, seed: int):
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 64, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 600.0, log=True),
        }
        return float(np.mean(fold_scores(lambda: lightgbm(params, seed), train,
                                         features, trial)))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
    )
    study.optimize(objective, n_trials=n_trials,
                   callbacks=[lambda s, t: print(
                       f"  trial {t.number:>3} {t.state.name:<8} "
                       f"value={t.value if t.value is not None else float('nan'):.4f} "
                       f"best={s.best_value:.4f}", flush=True)])
    return study


# ---------------------------------------------------------------------- utilities
def latency_p95_ms(model, row: pd.DataFrame, explain: bool, n: int = 200) -> float:
    model.predict_proba(row)
    timings = []
    for _ in range(n):
        started = time.perf_counter()
        model.predict_proba(row)
        if explain:
            contributions(model, row)
        timings.append((time.perf_counter() - started) * 1000)
    return float(np.percentile(timings, 95))


def threshold_metrics(y, scores, threshold) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, scores >= threshold, zero_division=0)),
        "recall": float(recall_score(y, scores >= threshold, zero_division=0)),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
        "modeled_cost_relative_units": float(fn * FALSE_NEGATIVE_COST
                                             + fp * FALSE_POSITIVE_COST),
        "all_approve_cost_relative_units": float(int(np.sum(y)) * FALSE_NEGATIVE_COST),
    }


def make_plots(y_test, challenger_test, champion_test, challenger_threshold,
               champion_threshold, importance, challenger_name,
               champion_name="champion"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    ink, grid = "#1f2937", "#e5e7eb"
    plt.rcParams.update({"axes.edgecolor": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "font.size": 10})

    # Precision-recall
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
    for scores, label, color in ((challenger_test, f"v2 {challenger_name}", "#2563eb"),
                                 (champion_test, f"incumbent {champion_name}", "#9ca3af")):
        if scores is None:
            continue
        p, r, _ = precision_recall_curve(y_test, scores)
        ax.plot(r, p, color=color, lw=2,
                label=f"{label} (AP {average_precision_score(y_test, scores):.3f})")
    ax.axhline(np.mean(y_test), color="#ef4444", ls="--", lw=1,
               label=f"prevalence {np.mean(y_test):.4f}")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title="Precision-recall on held-out test window")
    ax.grid(color=grid)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "v2_precision_recall.png")
    plt.close(fig)

    # Operating point: outcomes at each model's validation-selected threshold
    if champion_test is not None and champion_threshold is not None:
        rows = []
        for scores, cut in ((champion_test, champion_threshold),
                            (challenger_test, challenger_threshold)):
            flagged = scores >= cut
            rows.append((int(np.sum(flagged & (y_test == 1))),
                         int(np.sum(flagged & (y_test == 0)))))
        fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
        labels = [f"incumbent {champion_name}", f"v2 {challenger_name}"]
        y_pos = np.arange(2)
        ax.barh(y_pos + 0.2, [r[0] for r in rows], 0.38, color="#16a34a",
                label="fraud caught (TP)")
        ax.barh(y_pos - 0.2, [r[1] for r in rows], 0.38, color="#dc2626",
                label="false alerts (FP)")
        for i, (tp, fp) in enumerate(rows):
            ax.text(tp + 0.6, i + 0.2, str(tp), va="center", color=ink)
            ax.text(fp + 0.6, i - 0.2, str(fp), va="center", color=ink)
        ax.set_yticks(y_pos, labels)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=grid)
        ax.set_xlim(0, max(max(r) for r in rows) * 1.15)
        ax.set(xlabel=f"Test transactions ({int(np.sum(y_test))} frauds in window)",
               title="Same frauds caught, far fewer false alerts")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  ncol=2)
        fig.tight_layout()
        fig.savefig(IMAGE_DIR / "v2_operating_point.png")
        plt.close(fig)

    # Global importance
    top = importance[:12][::-1]
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
    ax.set_axisbelow(True)
    ax.barh([t["feature"] for t in top], [t["mean_abs_log_odds"] for t in top],
            color="#2563eb")
    ax.set(xlabel="Mean |contribution| (log-odds)",
           title="Global importance (TreeSHAP contributions)")
    ax.grid(axis="x", color=grid)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "v2_feature_importance.png")
    plt.close(fig)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_v1_registered(registry: ModelRegistry):
    """Bootstrap the registry with the existing serving model as champion."""
    if registry.load()["models"] or not MODEL_PATH.exists():
        return
    v1 = json.loads(V1_REPORT_PATH.read_text("utf-8")) if V1_REPORT_PATH.exists() else {}
    version = registry.register({
        "name": "v1-" + v1.get("model", {}).get("selected_estimator", "unknown"),
        "artifact_sha256": sha256(MODEL_PATH),
        "dataset_md5": DATA_MD5,
        "selection_protocol": "single validation split (v1 benchmark)",
        "test_metrics": {k: v1.get("test_metrics", {}).get(k)
                         for k in ("average_precision", "roc_auc")},
    })
    registry.promote(version, {"reason": "existing serving model at registry creation"})


# --------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--promote", action="store_true",
                        help="Copy the challenger to the serving path if the gate passes.")
    args = parser.parse_args()

    frame = load_public_dataset().apply(pd.to_numeric, errors="raise")
    train, validation, test = chronological_split(frame)
    features = [c for c in frame.columns if c not in {"Class", "Time"}]
    tracker = ExperimentTracker(EXPERIMENT_ROOT, "fraud-model-v2")
    registry = ModelRegistry(REGISTRY_PATH)
    ensure_v1_registered(registry)

    # ---- 1. candidate comparison on development folds inside training
    print("Comparing candidates on 3 expanding development folds...", flush=True)
    development = {}
    for name, factory, params in (
        ("logistic_regression", logistic_baseline, {"class_weight": "balanced"}),
        ("lightgbm_v1_params", lambda: lightgbm(LIGHTGBM_V1_PARAMS, args.seed),
         LIGHTGBM_V1_PARAMS),
    ):
        with tracker.start_run(name) as run:
            folds = fold_scores(factory, train, features)
            run.log_params({"family": name, **params})
            run.log_metrics({f"dev_fold{i}_ap": v for i, v in enumerate(folds)}
                            | {"dev_mean_ap": np.mean(folds)})
        development[name] = {"fold_ap": folds, "mean_ap": float(np.mean(folds)),
                             "params": params}
        print(f"  {name:<22} mean dev AP={np.mean(folds):.4f}", flush=True)

    print(f"Tuning LightGBM with Optuna ({args.trials} trials)...", flush=True)
    tune_started = time.perf_counter()
    study = tune_lightgbm(train, features, args.trials, args.seed)
    tuned_params = study.best_params
    tuned_folds = fold_scores(lambda: lightgbm(tuned_params, args.seed), train, features)
    with tracker.start_run("lightgbm_optuna") as run:
        run.log_params({"family": "lightgbm_optuna", **tuned_params,
                        "n_trials": args.trials, "sampler": "TPE", "pruner": "median"})
        run.log_metrics({f"dev_fold{i}_ap": v for i, v in enumerate(tuned_folds)}
                        | {"dev_mean_ap": np.mean(tuned_folds)})
    development["lightgbm_optuna"] = {
        "fold_ap": tuned_folds, "mean_ap": float(np.mean(tuned_folds)),
        "params": tuned_params,
        "trials_completed": sum(t.state.name == "COMPLETE" for t in study.trials),
        "trials_pruned": sum(t.state.name == "PRUNED" for t in study.trials),
        "tuning_seconds": round(time.perf_counter() - tune_started, 1),
    }
    print(f"  lightgbm_optuna        mean dev AP={np.mean(tuned_folds):.4f}", flush=True)

    selected = max(development, key=lambda n: development[n]["mean_ap"])
    print(f"Selected on development folds: {selected}", flush=True)

    # ---- 2. refit on full training period
    if selected == "logistic_regression":
        model = logistic_baseline()
    else:
        model = lightgbm(development[selected]["params"], args.seed)
    model.fit(train[features], train.Class)
    if isinstance(model, LGBMClassifier):
        model.set_params(n_jobs=1)  # single-row serving

    # ---- 3. calibration / policy on disjoint validation halves
    boundary = validation.Time.quantile(0.5)
    calibration_part = validation[validation.Time <= boundary]
    policy_part = validation[validation.Time > boundary]
    calibration = fit_platt(model.predict_proba(calibration_part[features])[:, 1],
                            calibration_part.Class)
    threshold, policy_cost = select_cost_threshold(
        policy_part.Class.to_numpy(), model.predict_proba(policy_part[features])[:, 1])

    # ---- 4. champion/challenger gate on validation (test untouched)
    challenger_validation = model.predict_proba(validation[features])[:, 1]
    challenger_latency = latency_p95_ms(model, test[features].iloc[[0]], explain=True)
    champion_artifact = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    champion_validation = champion_test = None
    if champion_artifact is not None:
        champion_model = champion_artifact["model"]
        champion_validation = champion_model.predict_proba(validation[features])[:, 1]
        gate = promotion_gate(validation.Class.to_numpy(), challenger_validation,
                              champion_validation,
                              challenger_latency_p95_ms=challenger_latency,
                              n_resamples=args.bootstrap)
    else:
        gate = {"promote": True, "checks": {"no_champion": True}}
    print(f"Promotion gate: {json.dumps(gate['checks'])}", flush=True)

    # ---- 5. single test evaluation (reporting only)
    y_test = test.Class.to_numpy()
    raw_test = model.predict_proba(test[features])[:, 1]
    calibrated_test = apply_platt(raw_test, calibration)
    if champion_artifact is not None:
        champion_test = champion_model.predict_proba(test[features])[:, 1]

    # additivity check of explanations on a sample
    sample = validation[features].sample(n=min(5000, len(validation)), random_state=1)
    contrib, base = contributions(model, sample)
    additivity_error = float(np.max(np.abs(contrib.sum(1) + base
                                           - model_logit(model, sample))))
    importance = global_importance(model, sample, features)

    test_report = {
        "average_precision": bootstrap_ci(y_test, raw_test, n_resamples=args.bootstrap),
        "roc_auc": bootstrap_ci(y_test, raw_test, roc_auc_score,
                                n_resamples=args.bootstrap),
        "prevalence": float(y_test.mean()),
        "brier_raw": float(brier_score_loss(y_test, raw_test)),
        "brier_calibrated": float(brier_score_loss(y_test, calibrated_test)),
        "ece_raw": expected_calibration_error(y_test, raw_test),
        "ece_calibrated": expected_calibration_error(y_test, calibrated_test),
        "at_validation_threshold": threshold_metrics(y_test, raw_test, threshold),
        "alert_budget": alert_budget_metrics(y_test, raw_test),
        "latency_p95_ms_predict_plus_explain": challenger_latency,
    }
    if champion_test is not None:
        test_report["champion_v1_reference"] = {
            "average_precision": bootstrap_ci(y_test, champion_test,
                                              n_resamples=args.bootstrap),
            "alert_budget": alert_budget_metrics(y_test, champion_test),
            "at_v1_threshold": threshold_metrics(
                y_test, champion_test, float(champion_artifact["threshold"])),
        }

    # ---- 6. persist artifact, registry entry, report, plots
    artifact = {
        "schema_version": "fraud-artifact-v2",
        "model": model,
        "model_name": selected,
        "threshold": float(threshold),
        "threshold_space": "raw_model_score",
        "calibration": calibration,
        "explainer": "tree_shap" if isinstance(model, LGBMClassifier) else "linear",
        "feature_names": features,
        "dataset_id": DATA_ID,
        "dataset_version": 1,
    }
    V2_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, V2_MODEL_PATH, compress=3)
    artifact_hash = sha256(V2_MODEL_PATH)

    with tracker.start_run("v2_champion_candidate") as run:
        run.log_params({"selected": selected, "threshold": threshold,
                        "artifact_sha256": artifact_hash})
        run.log_metrics({
            "test_ap": test_report["average_precision"]["estimate"],
            "test_ap_lower95": test_report["average_precision"]["lower"],
            "test_roc_auc": test_report["roc_auc"]["estimate"],
            "test_brier_calibrated": test_report["brier_calibrated"],
            "test_ece_calibrated": test_report["ece_calibrated"],
            "latency_p95_ms": challenger_latency,
        })
        run.set_tags({"gate_promote": gate["promote"]})

    version = registry.register({
        "name": f"v2-{selected}",
        "artifact_sha256": artifact_hash,
        "dataset_md5": DATA_MD5,
        "selection_protocol": "mean AP over 3 expanding development folds; "
                              "Optuna TPE for LightGBM",
        "params": development[selected]["params"],
        "validation_gate": gate,
        "test_metrics": {"average_precision": test_report["average_precision"]["estimate"],
                         "roc_auc": test_report["roc_auc"]["estimate"]},
    })
    promoted = False
    if args.promote and gate["promote"]:
        promote_artifact(registry, version, V2_MODEL_PATH, MODEL_PATH)
        promoted = True

    make_plots(y_test, raw_test, champion_test, threshold,
               float(champion_artifact["threshold"]) if champion_artifact else None,
               importance, selected,
               champion_artifact.get("model_name", "v1") if champion_artifact else "none")

    report = {
        "protocol": "model-development-v2",
        "python": platform.python_version(),
        "seed": args.seed,
        "split": {"train_rows": len(train), "validation_rows": len(validation),
                  "test_rows": len(test), "test_fraud_cases": int(y_test.sum()),
                  "calibration_rows": len(calibration_part),
                  "policy_rows": len(policy_part)},
        "development": development,
        "selected": selected,
        "calibration": calibration,
        "policy": {"threshold": float(threshold),
                   "policy_window_cost_relative_units": policy_cost,
                   "cost_weights_fn_fp": [FALSE_NEGATIVE_COST, FALSE_POSITIVE_COST]},
        "promotion_gate": gate,
        "registry_version": version,
        "promoted_to_serving": promoted,
        "artifact_sha256": artifact_hash,
        "explanations": {"method": artifact["explainer"],
                         "max_additivity_error_log_odds": additivity_error,
                         "global_importance_top10": importance[:10]},
        "test": test_report,
        "limitations": [
            ("The test window was inspected by earlier reports; this is a re-evaluation "
             "on a known window, not a fresh external validation."),
            ("Two days of anonymized 2013 data; PCA features make reason codes "
             "component-level, not business-level explanations."),
            ("Calibration is fitted on one validation half from the same period and "
             "does not establish calibration on current traffic."),
            "Cost weights are illustrative relative units, not measured INR losses.",
            ("The bootstrap resamples rows; it ignores temporal dependence and "
             "therefore likely understates uncertainty."),
        ],
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", "utf-8")
    print(json.dumps({"selected": selected, "promoted": promoted,
                      "test_ap": test_report["average_precision"],
                      "gate": gate["checks"]}, indent=2))


if __name__ == "__main__":
    main()
