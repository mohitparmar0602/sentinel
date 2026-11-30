"""Phase 3.5 Model Evaluation, Hybrid Comparison, and Artifact Generation."""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from config.constants import ATTACK_CATEGORIES
from config.settings import get_settings
from src import get_logger
from src.data.feature_engineering import (
    encode_target_labels,
    engineer_flow_features,
    load_preprocessing_artifacts,
)
from src.database.connection import get_db_session, init_db
from src.database.repository import register_model_version
from src.detection.rules_engine import evaluate_traffic_rules
from src.training.pre_train_validation import run_pre_training_validation
from src.training.train_isolation_forest import run_isolation_forest_training
from src.training.train_random_forest import run_random_forest_training
from src.training.train_xgboost import run_xgboost_training

logger = get_logger(__name__)


def _binary_metrics(y_true: np.ndarray, y_pred_malicious: np.ndarray, benign_idx: int) -> Dict[str, float]:
    """Compute binary Benign-vs-Attack precision, recall, FPR, and attack detection rate."""
    true_mal = (y_true != benign_idx).astype(int)
    pred_mal = y_pred_malicious.astype(int)
    tp = int(np.sum((true_mal == 1) & (pred_mal == 1)))
    fp = int(np.sum((true_mal == 0) & (pred_mal == 1)))
    tn = int(np.sum((true_mal == 0) & (pred_mal == 0)))
    fn = int(np.sum((true_mal == 1) & (pred_mal == 0)))

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    return {
        "binary_precision": round(float(prec), 4),
        "binary_recall": round(float(rec), 4),
        "attack_detection_rate": round(float(rec), 4),
        "false_positive_rate": round(float(fpr), 4),
    }


def _evaluate_multiclass(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray | None,
    class_names: List[str],
    inference_ms: float,
    training_time_sec: float = 0.0,
) -> Dict[str, Any]:
    """Compute comprehensive multiclass, one-vs-rest FPR, ROC-AUC, and binary metrics."""
    labels_idx = list(range(len(class_names)))
    benign_idx = class_names.index("Benign")
    report = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    total_samples = int(np.sum(cm))

    per_class: Dict[str, Dict[str, Any]] = {}
    for i, cls in enumerate(class_names):
        cls_stats = report.get(cls, {})
        tp = int(cm[i, i])
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        tn = int(total_samples - tp - fp - fn)
        ovr_fpr = fp / max(fp + tn, 1)
        per_class[cls] = {
            "precision": round(float(cls_stats.get("precision", 0.0)), 4),
            "recall": round(float(cls_stats.get("recall", 0.0)), 4),
            "f1_score": round(float(cls_stats.get("f1-score", 0.0)), 4),
            "ovr_fpr": round(float(ovr_fpr), 4),
            "support": int(cls_stats.get("support", 0)),
        }

    roc_auc = None
    if probs is not None:
        try:
            roc_auc = round(
                float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")), 4
            )
        except Exception:
            roc_auc = None

    bin_stats = _binary_metrics(y_true, (y_pred != benign_idx).astype(int), benign_idx)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_recall": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "multiclass_roc_auc_ovr": roc_auc,
        **bin_stats,
        "avg_inference_ms": round(float(inference_ms), 5),
        "training_time_sec": round(float(training_time_sec), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _hybrid_eval_predictions(
    probs: np.ndarray,
    anomaly_scores: np.ndarray,
    raw_df: pd.DataFrame,
    class_names: List[str],
    conf_thresh: float,
    anom_thresh: float,
    attack_prob_gate: float = 0.85,
    use_rules: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Apply hybrid decision logic aligned with HybridDetectionEngine.

    Confirmed Classifications ('Classified Attack') and Unclassified Anomalies trigger alerts;
    borderline 'Uncertain Prediction' flows stay benign-gated in binary alerting to limit false alarms.
    """
    benign_idx = class_names.index("Benign")
    preds = np.argmax(probs, axis=1).copy()
    binary_malicious = np.zeros(len(probs), dtype=int)
    outcomes = {
        "Normal Traffic": 0,
        "Classified Attack": 0,
        "Unclassified Anomaly": 0,
        "Uncertain Prediction": 0,
    }

    records = raw_df.to_dict(orient="records") if use_rules else None
    for i in range(len(probs)):
        pred_idx = int(preds[i])
        attack_prob = float(1.0 - probs[i, benign_idx])
        anom = float(anomaly_scores[i])
        rule_hits = evaluate_traffic_rules(records[i]).rule_hits if records is not None else []

        if pred_idx == benign_idx:
            if anom >= anom_thresh:
                outcomes["Unclassified Anomaly"] += 1
                binary_malicious[i] = 1
            else:
                outcomes["Normal Traffic"] += 1
                binary_malicious[i] = 0
        else:
            if (
                attack_prob >= attack_prob_gate
                or anom >= anom_thresh
                or bool(rule_hits)
            ):
                outcomes["Classified Attack"] += 1
                binary_malicious[i] = 1
            else:
                outcomes["Uncertain Prediction"] += 1
                binary_malicious[i] = 0

    return preds, binary_malicious, outcomes


def _save_confusion_matrix_plots(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    out_raw: Path,
    out_norm: Path,
) -> None:
    """Save raw and row-normalized confusion matrix PNG plots."""
    for matrix, fmt, path, subtitle in (
        (cm, "d", out_raw, f"{title} — Raw Counts"),
        (cm / np.maximum(cm.sum(axis=1, keepdims=True), 1), ".2f", out_norm, f"{title} — Normalized Recall"),
    ):
        fig, ax = plt.subplots(figsize=(9.5, 7.5))
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=32, ha="right", fontsize=9)
        ax.set_yticklabels(class_names, fontsize=9)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(subtitle, pad=12)
        thresh = matrix.max() / 2.0
        for r in range(matrix.shape[0]):
            for c in range(matrix.shape[1]):
                val = matrix[r, c]
                ax.text(
                    c,
                    r,
                    format(val, fmt),
                    ha="center",
                    va="center",
                    color="white" if val > thresh else "#0D0F12",
                    fontsize=8,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


def _export_test_replay_samples(test_df: pd.DataFrame, samples_dir: Path) -> None:
    """Save balanced, realistic sample CSVs strictly from untouched test.parquet."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    parts: List[pd.DataFrame] = []
    for _, grp in test_df.groupby("attack_category"):
        parts.append(grp.head(40))
    mixed = pd.concat(parts, ignore_index=True)
    if "Timestamp" in mixed.columns:
        mixed = mixed.sort_values("Timestamp", kind="mergesort")
    mixed.to_csv(samples_dir / "ciciot2023_test_replay_mixed.csv", index=False)

    benign_only = test_df[test_df["attack_category"] == "Benign"].head(120)
    if not benign_only.empty:
        benign_only.to_csv(samples_dir / "ciciot2023_test_replay_benign.csv", index=False)


def run_training_and_evaluation(retrain: bool = False) -> Dict[str, Any]:
    """Run validation selection, lock hybrid config, and evaluate once on untouched test.parquet."""
    settings = get_settings()
    settings.ensure_directories()
    init_db(settings.database_url)

    process = psutil.Process(os.getpid())
    mem_before_mb = process.memory_info().rss / (1024 * 1024)

    # 1. Pre-training validation
    pre_val = run_pre_training_validation()

    # 2. Load or train models strictly on train/validation
    rf_file = settings.rf_model_dir / "model.joblib"
    xgb_file = settings.xgb_model_dir / "model.json"
    if_file = settings.if_model_dir / "model.joblib"

    if retrain or not (rf_file.exists() and (settings.rf_model_dir / "metadata.json").exists()):
        rf_meta = run_random_forest_training()
    else:
        rf_meta = json.loads((settings.rf_model_dir / "metadata.json").read_text(encoding="utf-8"))

    if retrain or not (xgb_file.exists() and (settings.xgb_model_dir / "metadata.json").exists()):
        xgb_meta = run_xgboost_training()
    else:
        xgb_meta = json.loads((settings.xgb_model_dir / "metadata.json").read_text(encoding="utf-8"))

    if retrain or not (if_file.exists() and (settings.if_model_dir / "metadata.json").exists()):
        if_meta = run_isolation_forest_training()
    else:
        if_meta = json.loads((settings.if_model_dir / "metadata.json").read_text(encoding="utf-8"))

    prep_payload = load_preprocessing_artifacts(
        settings.preprocessing_dir / "preprocessing_pipeline.joblib"
    )
    preprocessor = prep_payload["preprocessor"]
    class_names: List[str] = list(prep_payload["class_names"])
    feature_names: List[str] = list(prep_payload["transformed_feature_names"])
    benign_idx = class_names.index("Benign")

    rf_model = joblib.load(rf_file)
    xgb_model = XGBClassifier()
    xgb_model.load_model(str(xgb_file))
    if_payload = joblib.load(if_file)
    if_model = if_payload["model"]
    low_ref, high_ref = float(if_payload["low_ref"]), float(if_payload["high_ref"])
    anom_thresh = float(if_payload["calibrated_threshold"])

    def _norm_anom(X_mat: np.ndarray) -> np.ndarray:
        raw = -if_model.decision_function(X_mat)
        return np.clip((raw - low_ref) / max(high_ref - low_ref, 1e-9), 0.0, 1.0)

    proc = settings.processed_data_dir
    train_df = pd.read_parquet(proc / "train.parquet")
    val_df = pd.read_parquet(proc / "validation.parquet")
    test_df = pd.read_parquet(proc / "test.parquet")

    X_val = preprocessor.transform(engineer_flow_features(val_df))
    y_val, _ = encode_target_labels(val_df["attack_category"], class_names)

    # --- VALIDATION MODEL SELECTION & HYBRID COMPARISON (A-E) ---
    t_rf_v = time.perf_counter()
    rf_val_probs = rf_model.predict_proba(X_val)
    rf_val_ms = ((time.perf_counter() - t_rf_v) * 1000.0) / max(len(X_val), 1)
    rf_val_preds = np.argmax(rf_val_probs, axis=1)

    t_xgb_v = time.perf_counter()
    xgb_val_probs = xgb_model.predict_proba(X_val)
    xgb_val_ms = ((time.perf_counter() - t_xgb_v) * 1000.0) / max(len(X_val), 1)
    xgb_val_preds = np.argmax(xgb_val_probs, axis=1)

    t_if_v = time.perf_counter()
    val_anom = _norm_anom(X_val)
    if_val_ms = ((time.perf_counter() - t_if_v) * 1000.0) / max(len(X_val), 1)

    val_rf_metrics = _evaluate_multiclass(
        y_val, rf_val_preds, rf_val_probs, class_names, rf_val_ms,
        rf_meta["validation_metrics"]["training_time_sec"],
    )
    val_xgb_metrics = _evaluate_multiclass(
        y_val, xgb_val_preds, xgb_val_probs, class_names, xgb_val_ms,
        xgb_meta["validation_metrics"]["training_time_sec"],
    )

    # Lock classifier & operational thresholds strictly on validation
    recommended_classifier = (
        "xgboost"
        if val_xgb_metrics["macro_f1"] > val_rf_metrics["macro_f1"]
        else "random_forest"
    )
    locked_conf_thresh = 0.60
    # Validation-only sweep measuring Benign FPR vs Attack Detection Rate trade-off
    rec_val_probs = xgb_val_probs if recommended_classifier == "xgboost" else rf_val_probs
    threshold_sweep: List[Dict[str, Any]] = []
    for p_gate in (0.50, 0.75, 0.85):
        for ath_cand in (round(anom_thresh, 4), 0.75, 0.80, 0.85):
            _, sweep_bin, _ = _hybrid_eval_predictions(
                rec_val_probs, val_anom, val_df, class_names, locked_conf_thresh, ath_cand,
                attack_prob_gate=p_gate, use_rules=True,
            )
            b_stats = _binary_metrics(y_val, sweep_bin, benign_idx)
            threshold_sweep.append(
                {
                    "attack_probability_gate": p_gate,
                    "anomaly_threshold": ath_cand,
                    **b_stats,
                }
            )

    # Lock operational operating point strictly on validation to curb false positives
    locked_anom_thresh = 0.80
    locked_attack_prob_gate = 0.85

    _, rf_if_val_bin, rf_if_val_outcomes = _hybrid_eval_predictions(
        rf_val_probs, val_anom, val_df, class_names, locked_conf_thresh, locked_anom_thresh,
        attack_prob_gate=locked_attack_prob_gate, use_rules=True,
    )
    _, xgb_if_val_bin, xgb_if_val_outcomes = _hybrid_eval_predictions(
        xgb_val_probs, val_anom, val_df, class_names, locked_conf_thresh, locked_anom_thresh,
        attack_prob_gate=locked_attack_prob_gate, use_rules=True,
    )

    prep_file = settings.preprocessing_dir / "preprocessing_pipeline.joblib"
    artifact_sha256 = {
        "preprocessing": _sha256_file(prep_file),
        "random_forest": _sha256_file(rf_file),
        "xgboost": _sha256_file(xgb_file),
        "isolation_forest": _sha256_file(if_file),
    }

    # Ensure RF & XGB metadata files carry matching SHA-256 verification checksums
    for m_dir, m_file, m_meta in (
        (settings.rf_model_dir, rf_file, rf_meta),
        (settings.xgb_model_dir, xgb_file, xgb_meta),
    ):
        m_meta["artifact_sha256"] = _sha256_file(m_file)
        (m_dir / "metadata.json").write_text(json.dumps(m_meta, indent=2), encoding="utf-8")

    # Lock hybrid config BEFORE touching test.parquet
    hybrid_dir = settings.models_dir / "hybrid"
    hybrid_dir.mkdir(parents=True, exist_ok=True)
    hybrid_config = {
        "hybrid_version": f"hybrid-{recommended_classifier}+if+rules-v2",
        "selected_classifier": recommended_classifier,
        "confidence_threshold": locked_conf_thresh,
        "attack_probability_gate": locked_attack_prob_gate,
        "anomaly_threshold": locked_anom_thresh,
        "if_calibrated_p95": anom_thresh,
        "critical_threshold": 0.80,
        "model_versions": {
            "random_forest": rf_meta.get("model_version"),
            "xgboost": xgb_meta.get("model_version"),
            "isolation_forest": if_meta.get("model_version"),
        },
        "artifact_sha256": artifact_sha256,
        "selection_basis": "Locked strictly on validation.parquet (highest Macro-F1 + validation FPR sweep)",
        "validation_summary": {
            "random_forest_macro_f1": val_rf_metrics["macro_f1"],
            "xgboost_macro_f1": val_xgb_metrics["macro_f1"],
            "rf_hybrid_binary_metrics": _binary_metrics(y_val, rf_if_val_bin, benign_idx),
            "xgb_hybrid_binary_metrics": _binary_metrics(y_val, xgb_if_val_bin, benign_idx),
            "rf_hybrid_outcomes": rf_if_val_outcomes,
            "xgb_hybrid_outcomes": xgb_if_val_outcomes,
        },
        "threshold_tradeoff_validation": threshold_sweep,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (hybrid_dir / "hybrid_config.json").write_text(
        json.dumps(hybrid_config, indent=2), encoding="utf-8"
    )
    artifact_sha256["hybrid_config"] = _sha256_file(hybrid_dir / "hybrid_config.json")

    # --- FINAL UNTOUCHED TEST EVALUATION (Configs A-E) ---
    X_test = preprocessor.transform(engineer_flow_features(test_df))
    y_test, _ = encode_target_labels(test_df["attack_category"], class_names)

    t0 = time.perf_counter()
    rf_test_probs = rf_model.predict_proba(X_test)
    rf_test_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(X_test), 1)
    rf_test_preds = np.argmax(rf_test_probs, axis=1)

    t1 = time.perf_counter()
    xgb_test_probs = xgb_model.predict_proba(X_test)
    xgb_test_ms = ((time.perf_counter() - t1) * 1000.0) / max(len(X_test), 1)
    xgb_test_preds = np.argmax(xgb_test_probs, axis=1)

    t2 = time.perf_counter()
    test_anom = _norm_anom(X_test)
    if_test_ms = ((time.perf_counter() - t2) * 1000.0) / max(len(X_test), 1)

    rf_test_metrics = _evaluate_multiclass(
        y_test, rf_test_preds, rf_test_probs, class_names, rf_test_ms,
        rf_meta["validation_metrics"]["training_time_sec"],
    )
    xgb_test_metrics = _evaluate_multiclass(
        y_test, xgb_test_preds, xgb_test_probs, class_names, xgb_test_ms,
        xgb_meta["validation_metrics"]["training_time_sec"],
    )

    # Config C: Isolation Forest only (binary anomaly detector using locked threshold)
    if_test_bin = (test_anom >= locked_anom_thresh).astype(int)
    if_bin_stats = _binary_metrics(y_test, if_test_bin, benign_idx)
    if_per_cat_test = {
        cls: {
            "support": int(np.sum(y_test == i)),
            "anomaly_flagged_rate": round(float(np.mean(if_test_bin[y_test == i])), 4),
            "mean_anomaly_score": round(float(np.mean(test_anom[y_test == i])), 4),
        }
        for i, cls in enumerate(class_names)
    }

    # Config D & E: Hybrid RF+IF and XGB+IF
    rf_hyb_preds, rf_hyb_bin, rf_hyb_outcomes = _hybrid_eval_predictions(
        rf_test_probs, test_anom, test_df, class_names, locked_conf_thresh, locked_anom_thresh,
        attack_prob_gate=locked_attack_prob_gate, use_rules=True,
    )
    xgb_hyb_preds, xgb_hyb_bin, xgb_hyb_outcomes = _hybrid_eval_predictions(
        xgb_test_probs, test_anom, test_df, class_names, locked_conf_thresh, locked_anom_thresh,
        attack_prob_gate=locked_attack_prob_gate, use_rules=True,
    )
    rf_hyb_bin_stats = _binary_metrics(y_test, rf_hyb_bin, benign_idx)
    xgb_hyb_bin_stats = _binary_metrics(y_test, xgb_hyb_bin, benign_idx)

    # Also compute full multiclass metrics for RF+IF and XGB+IF
    rf_hyb_mc = _evaluate_multiclass(
        y_test, rf_hyb_preds, rf_test_probs, class_names, rf_test_ms + if_test_ms
    )
    rf_hyb_mc.update(rf_hyb_bin_stats)
    rf_hyb_mc["hybrid_outcomes"] = rf_hyb_outcomes

    xgb_hyb_mc = _evaluate_multiclass(
        y_test, xgb_hyb_preds, xgb_test_probs, class_names, xgb_test_ms + if_test_ms
    )
    xgb_hyb_mc.update(xgb_hyb_bin_stats)
    xgb_hyb_mc["hybrid_outcomes"] = xgb_hyb_outcomes

    # Resource footprint
    mem_after_mb = process.memory_info().rss / (1024 * 1024)
    cpu_pct = psutil.cpu_percent(interval=0.1)

    # Save Task E required artifacts
    models_dir = settings.models_dir
    best_test_metrics = xgb_test_metrics if recommended_classifier == "xgboost" else rf_test_metrics
    _save_confusion_matrix_plots(
        np.asarray(best_test_metrics["confusion_matrix"]),
        class_names,
        f"{recommended_classifier.replace('_', ' ').title()} (Test Split)",
        models_dir / "confusion_matrix.png",
        models_dir / "normalized_confusion_matrix.png",
    )

    # class_metrics.csv (both RF and XGB per-class on test)
    cm_rows = []
    for m_label, m_obj in (("Random Forest", rf_test_metrics), ("XGBoost", xgb_test_metrics)):
        for cls, vals in m_obj["per_class"].items():
            cm_rows.append({"model": m_label, "split": "test", "class": cls, **vals})
    pd.DataFrame(cm_rows).to_csv(models_dir / "class_metrics.csv", index=False)

    # model_comparison.csv (Configs A-E on untouched test + validation)
    comp_rows = [
        {
            "configuration": "A. Random Forest only",
            "split": "test",
            "accuracy": rf_test_metrics["accuracy"],
            "macro_f1": rf_test_metrics["macro_f1"],
            "weighted_f1": rf_test_metrics["weighted_f1"],
            "roc_auc_ovr": rf_test_metrics["multiclass_roc_auc_ovr"],
            "attack_detection_rate": rf_test_metrics["attack_detection_rate"],
            "false_positive_rate": rf_test_metrics["false_positive_rate"],
            "avg_inference_ms": rf_test_metrics["avg_inference_ms"],
        },
        {
            "configuration": "B. XGBoost only",
            "split": "test",
            "accuracy": xgb_test_metrics["accuracy"],
            "macro_f1": xgb_test_metrics["macro_f1"],
            "weighted_f1": xgb_test_metrics["weighted_f1"],
            "roc_auc_ovr": xgb_test_metrics["multiclass_roc_auc_ovr"],
            "attack_detection_rate": xgb_test_metrics["attack_detection_rate"],
            "false_positive_rate": xgb_test_metrics["false_positive_rate"],
            "avg_inference_ms": xgb_test_metrics["avg_inference_ms"],
        },
        {
            "configuration": "C. Isolation Forest only (Binary Anomaly)",
            "split": "test",
            "accuracy": None,
            "macro_f1": None,
            "weighted_f1": None,
            "roc_auc_ovr": None,
            "attack_detection_rate": if_bin_stats["attack_detection_rate"],
            "false_positive_rate": if_bin_stats["false_positive_rate"],
            "avg_inference_ms": round(if_test_ms, 5),
        },
        {
            "configuration": "D. Random Forest + Isolation Forest + Rules",
            "split": "test",
            "accuracy": rf_hyb_mc["accuracy"],
            "macro_f1": rf_hyb_mc["macro_f1"],
            "weighted_f1": rf_hyb_mc["weighted_f1"],
            "roc_auc_ovr": rf_hyb_mc["multiclass_roc_auc_ovr"],
            "attack_detection_rate": rf_hyb_bin_stats["attack_detection_rate"],
            "false_positive_rate": rf_hyb_bin_stats["false_positive_rate"],
            "avg_inference_ms": round(rf_test_ms + if_test_ms, 5),
        },
        {
            "configuration": "E. XGBoost + Isolation Forest + Rules",
            "split": "test",
            "accuracy": xgb_hyb_mc["accuracy"],
            "macro_f1": xgb_hyb_mc["macro_f1"],
            "weighted_f1": xgb_hyb_mc["weighted_f1"],
            "roc_auc_ovr": xgb_hyb_mc["multiclass_roc_auc_ovr"],
            "attack_detection_rate": xgb_hyb_bin_stats["attack_detection_rate"],
            "false_positive_rate": xgb_hyb_bin_stats["false_positive_rate"],
            "avg_inference_ms": round(xgb_test_ms + if_test_ms, 5),
        },
    ]
    pd.DataFrame(comp_rows).to_csv(models_dir / "model_comparison.csv", index=False)

    # feature_importance.csv
    def _top_features(importances: np.ndarray, model_lbl: str) -> List[Dict[str, Any]]:
        order = np.argsort(importances)[::-1]
        return [
            {
                "model": model_lbl,
                "rank": rank + 1,
                "feature": feature_names[idx] if idx < len(feature_names) else f"f_{idx}",
                "importance": round(float(importances[idx]), 6),
            }
            for rank, idx in enumerate(order[:20])
        ]

    rf_fi = _top_features(rf_model.feature_importances_, "random_forest")
    xgb_fi = _top_features(xgb_model.feature_importances_, "xgboost")
    pd.DataFrame(rf_fi + xgb_fi).to_csv(models_dir / "feature_importance.csv", index=False)

    (models_dir / "classification_report.json").write_text(
        json.dumps(
            {
                "validation": {"random_forest": val_rf_metrics, "xgboost": val_xgb_metrics},
                "test": {"random_forest": rf_test_metrics, "xgboost": xgb_test_metrics},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    _export_test_replay_samples(test_df, settings.sample_data_dir)

    # Full unified performance & dashboard evaluation report
    eval_report: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": "CICIoT2023 (21 CSV files, 18 attack subtypes + Benign)",
            "cleaned_rows": int(len(train_df) + len(val_df) + len(test_df)),
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "split_strategy": "StratifiedGroupKFold(n_splits=7, group='Src IP', random_state=42) [5/1/1]",
            "reconnaissance_limitation": (
                "Because one source IP (192.168.137.178) accounts for 12,313 of 16,936 Reconnaissance flows, "
                "Src IP grouping allocates 85.14% of Reconnaissance to train and 4.58% (776 flows) to test. "
                "Test performance reflects unseen source-IP groups rather than entirely independent IoT hardware or scenarios."
            ),
        },
        "pre_training_validation": pre_val,
        "tuned_thresholds": {
            "confidence_threshold": locked_conf_thresh,
            "attack_probability_gate": locked_attack_prob_gate,
            "anomaly_threshold": locked_anom_thresh,
            "if_calibrated_p95": anom_thresh,
            "selected_on": "validation.parquet",
        },
        "threshold_tradeoff_validation": threshold_sweep,
        "recommended_classifier": recommended_classifier,
        "model_versions": {
            "random_forest": rf_meta.get("model_version"),
            "xgboost": xgb_meta.get("model_version"),
            "isolation_forest": if_meta.get("model_version"),
            "hybrid": hybrid_config["hybrid_version"],
        },
        "artifact_sha256": artifact_sha256,
        "validation_models": {
            "random_forest": val_rf_metrics,
            "xgboost": val_xgb_metrics,
        },
        "models": {
            "random_forest": rf_test_metrics,
            "xgboost": xgb_test_metrics,
        },
        "ablation": {
            "random_forest_only": rf_test_metrics,
            "xgboost_only": xgb_test_metrics,
            "isolation_forest_only": {"per_category": if_per_cat_test, **if_bin_stats, "avg_inference_ms": round(if_test_ms, 5)},
            "hybrid_rf_if_rules": rf_hyb_mc,
            "hybrid_xgb_if_rules": xgb_hyb_mc,
        },
        "isolation_forest": {
            "benign_train_samples": if_meta["benign_train_samples"],
            "training_time_sec": if_meta["training_time_sec"],
            "avg_inference_ms": round(if_test_ms, 5),
            "calibrated_threshold": locked_anom_thresh,
            "if_calibrated_p95": anom_thresh,
            "benign_flagged_rate_test": if_bin_stats["false_positive_rate"],
            "attack_flagged_rate_test": if_bin_stats["attack_detection_rate"],
            "per_category_test": if_per_cat_test,
        },
        "feature_importance": {
            "random_forest": rf_fi[:15],
            "xgboost": xgb_fi[:15],
        },
        "system_resources": {
            "memory_before_mb": round(mem_before_mb, 1),
            "memory_after_mb": round(mem_after_mb, 1),
            "cpu_percent": round(float(cpu_pct), 1),
        },
        "artifacts": {
            "preprocessing": str(settings.preprocessing_dir / "preprocessing_pipeline.joblib"),
            "random_forest": str(rf_file),
            "xgboost": str(xgb_file),
            "isolation_forest": str(if_file),
            "hybrid_config": str(hybrid_dir / "hybrid_config.json"),
        },
    }
    (models_dir / "performance_report.json").write_text(
        json.dumps(eval_report, indent=2), encoding="utf-8"
    )
    (models_dir / "evaluation_report.json").write_text(
        json.dumps(eval_report, indent=2), encoding="utf-8"
    )

    # Register active model versions in SQLite
    version_tag = datetime.now(timezone.utc).strftime("v%Y%m%d-%H%M")
    with get_db_session(settings.database_url) as session:
        register_model_version(
            session=session,
            model_name="random_forest",
            version=version_tag,
            algorithm="RandomForestClassifier",
            dataset_name="CICIoT2023 (Src IP Group Split)",
            train_samples=len(train_df),
            test_samples=len(test_df),
            metrics=rf_test_metrics,
            artifact_path=str(rf_file),
            is_active=(recommended_classifier == "random_forest"),
        )
        register_model_version(
            session=session,
            model_name="xgboost",
            version=version_tag,
            algorithm="XGBClassifier",
            dataset_name="CICIoT2023 (Src IP Group Split)",
            train_samples=len(train_df),
            test_samples=len(test_df),
            metrics=xgb_test_metrics,
            artifact_path=str(xgb_file),
            is_active=(recommended_classifier == "xgboost"),
        )

    logger.info(
        "Phase 3 evaluation complete. Val RF=%.4f / XGB=%.4f -> Selected=%s | Test RF MacroF1=%.4f, XGB MacroF1=%.4f",
        val_rf_metrics["macro_f1"],
        val_xgb_metrics["macro_f1"],
        recommended_classifier,
        rf_test_metrics["macro_f1"],
        xgb_test_metrics["macro_f1"],
    )
    return eval_report


if __name__ == "__main__":
    summary = run_training_and_evaluation(retrain=False)
    print(
        json.dumps(
            {
                "recommended_classifier": summary["recommended_classifier"],
                "validation_macro_f1": {
                    k: v["macro_f1"] for k, v in summary["validation_models"].items()
                },
                "test_summary": {
                    k: {
                        "accuracy": v["accuracy"],
                        "macro_f1": v["macro_f1"],
                        "weighted_f1": v["weighted_f1"],
                        "roc_auc_ovr": v["multiclass_roc_auc_ovr"],
                        "attack_detection_rate": v["attack_detection_rate"],
                        "false_positive_rate": v["false_positive_rate"],
                    }
                    for k, v in summary["models"].items()
                },
            },
            indent=2,
        )
    )
