"""Phase 3.2 Random Forest multiclass classifier training and validation tuning."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from config.constants import ATTACK_CATEGORIES
from config.settings import get_settings
from src import get_logger
from src.data.feature_engineering import (
    encode_target_labels,
    engineer_flow_features,
    load_preprocessing_artifacts,
)

logger = get_logger(__name__)


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    output_dir: Path,
    n_estimators: int = 200,
    max_depth: int = 28,
    min_samples_leaf: int = 2,
    class_weight: str | None = "balanced_subsample",
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train a Random Forest classifier and persist model.joblib (plus rf_model.joblib)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        n_jobs=-1,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    train_sec = time.perf_counter() - start

    artifact_path = output_dir / "model.joblib"
    joblib.dump(model, artifact_path)
    joblib.dump(model, output_dir / "rf_model.joblib")
    size_mb = round(artifact_path.stat().st_size / (1024 * 1024), 3)
    return {
        "model": model,
        "artifact_path": str(artifact_path),
        "training_time_sec": round(train_sec, 4),
        "model_size_mb": size_mb,
    }


def run_random_forest_training(random_state: int = 42) -> Dict[str, Any]:
    """Train and compare Random Forest configurations strictly on train/validation splits."""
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

    candidates = [
        {"name": "rf_baseline", "n_estimators": 150, "max_depth": 24, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": "balanced_subsample"},
        {"name": "rf_deep_reg", "n_estimators": 220, "max_depth": 32, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": "balanced_subsample"},
        {"name": "rf_balanced", "n_estimators": 200, "max_depth": 28, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": "balanced"},
        {"name": "rf_reg_d6_leaf100", "n_estimators": 150, "max_depth": 6, "min_samples_leaf": 100, "max_features": 0.25, "class_weight": "balanced_subsample"},
        {"name": "rf_reg_d5_leaf250", "n_estimators": 180, "max_depth": 5, "min_samples_leaf": 250, "max_features": 0.2, "class_weight": "balanced_subsample"},
    ]

    trials: List[Dict[str, Any]] = []
    best_trial: Optional[Dict[str, Any]] = None
    best_model = None

    for cfg in candidates:
        t0 = time.perf_counter()
        clf = RandomForestClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            max_features=cfg["max_features"],
            class_weight=cfg["class_weight"],
            n_jobs=-1,
            random_state=random_state,
        )
        clf.fit(X_train, y_train)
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
        logger.info("RF trial %s -> val_macro_f1=%.4f, val_acc=%.4f, fpr=%.4f", cfg["name"], val_macro_f1, val_acc, val_fpr)

        if best_trial is None or trial_rec["val_macro_f1"] > best_trial["val_macro_f1"]:
            best_trial = trial_rec
            best_model = clf

    out_dir = settings.rf_model_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.joblib"
    joblib.dump(best_model, model_path)
    joblib.dump(best_model, out_dir / "rf_model.joblib")
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 3)

    metadata = {
        "model_name": "random_forest",
        "model_version": f"rf-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M')}",
        "algorithm": "RandomForestClassifier",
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
        "artifact_path": str(model_path),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = run_random_forest_training()
    print(json.dumps(meta["validation_metrics"], indent=2))
