"""Phase 3.3 XGBoost multiclass classifier training and validation tuning."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from config.constants import ATTACK_CATEGORIES
from config.settings import get_settings
from src import get_logger
from src.data.feature_engineering import (
    encode_target_labels,
    engineer_flow_features,
    load_preprocessing_artifacts,
)

logger = get_logger(__name__)


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    output_dir: Path,
    n_estimators: int = 200,
    max_depth: int = 8,
    learning_rate: float = 0.10,
    use_sample_weights: bool = True,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train an XGBoost multiclass classifier and save model.json (+ xgb_model.joblib)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    sample_weights = (
        compute_sample_weight(class_weight="balanced", y=y_train)
        if use_sample_weights
        else None
    )
    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
    )
    model.fit(X_train, y_train, sample_weight=sample_weights)
    train_sec = time.perf_counter() - start

    json_path = output_dir / "model.json"
    model.save_model(str(json_path))
    joblib.dump(model, output_dir / "xgb_model.joblib")
    size_mb = round(json_path.stat().st_size / (1024 * 1024), 3)
    return {
        "model": model,
        "artifact_path": str(json_path),
        "training_time_sec": round(train_sec, 4),
        "model_size_mb": size_mb,
    }


def run_xgboost_training(random_state: int = 42) -> Dict[str, Any]:
    """Train and compare XGBoost configurations strictly on train/validation splits."""
    settings = get_settings()
    proc = settings.processed_data_dir
    prep_payload = load_preprocessing_artifacts(
        settings.preprocessing_dir / "preprocessing_pipeline.joblib"
    )
    preprocessor = prep_payload["preprocessor"]
    class_names: List[str] = list(prep_payload["class_names"])
    assert class_names == list(ATTACK_CATEGORIES), "Canonical class order mismatch."

    train_df = pd.read_parquet(proc / "train.parquet")
    val_df = pd.read_parquet(proc / "validation.parquet")

    X_train = preprocessor.transform(engineer_flow_features(train_df))
    X_val = preprocessor.transform(engineer_flow_features(val_df))
    y_train, _ = encode_target_labels(train_df["attack_category"], class_names)
    y_val, _ = encode_target_labels(val_df["attack_category"], class_names)

    balanced_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    candidates = [
        {"name": "xgb_weighted_d7", "n_estimators": 180, "max_depth": 7, "learning_rate": 0.10, "min_child_weight": 1, "reg_lambda": 1.0, "subsample": 0.85, "colsample_bytree": 0.85, "use_weights": True},
        {"name": "xgb_weighted_d9", "n_estimators": 220, "max_depth": 9, "learning_rate": 0.08, "min_child_weight": 1, "reg_lambda": 1.0, "subsample": 0.85, "colsample_bytree": 0.85, "use_weights": True},
        {"name": "xgb_unweighted_d8", "n_estimators": 200, "max_depth": 8, "learning_rate": 0.10, "min_child_weight": 1, "reg_lambda": 1.0, "subsample": 0.85, "colsample_bytree": 0.85, "use_weights": False},
        {"name": "xgb_weighted_reg_d3", "n_estimators": 150, "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 200, "reg_lambda": 100.0, "subsample": 0.6, "colsample_bytree": 0.35, "use_weights": True},
        {"name": "xgb_unweighted_reg_d2", "n_estimators": 150, "max_depth": 2, "learning_rate": 0.05, "min_child_weight": 300, "reg_lambda": 200.0, "subsample": 0.6, "colsample_bytree": 0.30, "use_weights": False},
    ]

    trials: List[Dict[str, Any]] = []
    best_trial: Optional[Dict[str, Any]] = None
    best_model = None

    for cfg in candidates:
        t0 = time.perf_counter()
        clf = XGBClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            min_child_weight=cfg["min_child_weight"],
            reg_lambda=cfg["reg_lambda"],
            subsample=cfg["subsample"],
            colsample_bytree=cfg["colsample_bytree"],
            objective="multi:softprob",
            num_class=len(class_names),
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=random_state,
        )
        clf.fit(
            X_train,
            y_train,
            sample_weight=balanced_weights if cfg["use_weights"] else None,
        )
        train_sec = time.perf_counter() - t0

        t_inf = time.perf_counter()
        val_probs = clf.predict_proba(X_val)
        inf_ms = ((time.perf_counter() - t_inf) * 1000.0) / max(len(X_val), 1)
        val_preds = np.argmax(val_probs, axis=1)

        val_acc = float(accuracy_score(y_val, val_preds))
        val_macro_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
        val_weighted_f1 = float(f1_score(y_val, val_preds, average="weighted", zero_division=0))
        benign_idx = class_names.index("Benign")
        benign_mask = y_val == benign_idx
        val_fpr = float(np.mean(val_preds[benign_mask] != benign_idx))

        trial_rec = {
            "config_name": cfg["name"],
            "hyperparameters": {k: v for k, v in cfg.items() if k != "name"},
            "training_time_sec": round(train_sec, 4),
            "val_inference_ms_per_flow": round(inf_ms, 5),
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "val_weighted_f1": round(val_weighted_f1, 4),
            "val_benign_fpr": round(val_fpr, 4),
        }
        trials.append(trial_rec)
        logger.info("XGB trial %s -> val_macro_f1=%.4f, val_acc=%.4f, fpr=%.4f", cfg["name"], val_macro_f1, val_acc, val_fpr)

        if best_trial is None or trial_rec["val_macro_f1"] > best_trial["val_macro_f1"]:
            best_trial = trial_rec
            best_model = clf

    out_dir = settings.xgb_model_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "model.json"
    best_model.save_model(str(json_path))
    joblib.dump(best_model, out_dir / "xgb_model.joblib")
    model_size_mb = round(json_path.stat().st_size / (1024 * 1024), 3)

    metadata = {
        "model_name": "xgboost",
        "model_version": f"xgb-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M')}",
        "algorithm": "XGBClassifier",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "preprocessing_artifact": str(settings.preprocessing_dir / "preprocessing_pipeline.joblib"),
        "feature_manifest": str(proc / "feature_manifest.json"),
        "canonical_class_mapping": {i: c for i, c in enumerate(class_names)},
        "preprocessed_feature_count": int(X_train.shape[1]),
        "dataset_split": {"train_rows": len(train_df), "val_rows": len(val_df), "grouping": "Src IP"},
        "selected_config": best_trial["config_name"],
        "hyperparameters": best_trial["hyperparameters"],
        "validation_metrics": best_trial,
        "all_validation_trials": trials,
        "model_size_mb": model_size_mb,
        "artifact_path": str(json_path),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = run_xgboost_training()
    print(json.dumps(meta["validation_metrics"], indent=2))
