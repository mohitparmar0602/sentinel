"""Phase 3.4 Isolation Forest anomaly detector trained strictly on Benign traffic."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from config.constants import ATTACK_CATEGORIES
from config.settings import get_settings
from src import get_logger
from src.data.feature_engineering import engineer_flow_features, load_preprocessing_artifacts

logger = get_logger(__name__)

BASELINE_PROFILE_FEATURES: List[str] = [
    "Flow Packets/s",
    "Flow Bytes/s",
    "Flow Duration",
    "Total Fwd Packet",
    "Total Bwd packets",
    "Average Packet Size",
    "SYN Flag Count",
    "RST Flag Count",
    "Flow IAT Mean",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_benign_baseline_profile(benign_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute finite Benign summary statistics strictly from Benign training traffic."""
    profile: Dict[str, Dict[str, float]] = {}
    for col in BASELINE_PROFILE_FEATURES:
        if col not in benign_df.columns:
            continue
        series = pd.to_numeric(benign_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if series.empty:
            continue
        arr = series.to_numpy(dtype=np.float64)
        profile[col] = {
            "median": round(float(np.median(arr)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "p99": round(float(np.percentile(arr, 99)), 4),
        }
    return profile


def train_isolation_forest(
    X_benign_train: np.ndarray,
    output_dir: Path,
    contamination: float = 0.03,
    n_estimators: int = 200,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit Isolation Forest on Benign training traffic and compute [0, 1] normalization bounds."""
    if len(X_benign_train) == 0:
        raise ValueError("Cannot train Isolation Forest without Benign training samples.")

    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples=min(4096, len(X_benign_train)),
        n_jobs=-1,
        random_state=random_state,
    )
    model.fit(X_benign_train)
    train_sec = time.perf_counter() - start

    # Negate decision_function so higher values represent stronger anomaly
    raw_scores = -model.decision_function(X_benign_train)
    low_ref = float(np.percentile(raw_scores, 5))
    high_ref = float(np.percentile(raw_scores, 99))
    if high_ref <= low_ref:
        high_ref = low_ref + 1.0

    payload = {
        "model": model,
        "low_ref": low_ref,
        "high_ref": high_ref,
        "contamination": contamination,
        "calibrated_threshold": 0.65,
    }
    artifact_path = output_dir / "model.joblib"
    joblib.dump(payload, artifact_path)
    joblib.dump(payload, output_dir / "if_model.joblib")
    size_mb = round(artifact_path.stat().st_size / (1024 * 1024), 3)
    return {
        "payload": payload,
        "artifact_path": str(artifact_path),
        "training_time_sec": round(train_sec, 4),
        "model_size_mb": size_mb,
    }


def _normalize_scores(model: IsolationForest, X: np.ndarray, low_ref: float, high_ref: float) -> np.ndarray:
    raw = -model.decision_function(X)
    return np.clip((raw - low_ref) / max(high_ref - low_ref, 1e-9), 0.0, 1.0)


def run_isolation_forest_training(
    target_benign_fpr: float = 0.05,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train Isolation Forest exclusively on Benign train.parquet and calibrate on validation.parquet."""
    settings = get_settings()
    proc = settings.processed_data_dir
    prep_payload = load_preprocessing_artifacts(
        settings.preprocessing_dir / "preprocessing_pipeline.joblib"
    )
    preprocessor = prep_payload["preprocessor"]

    train_df = pd.read_parquet(proc / "train.parquet")
    val_df = pd.read_parquet(proc / "validation.parquet")

    # Strictly filter ONLY Benign traffic for training
    benign_train_df = train_df[train_df["attack_category"] == "Benign"]
    assert set(benign_train_df["attack_category"].unique()) == {"Benign"}

    X_benign_train = preprocessor.transform(engineer_flow_features(benign_train_df))
    X_val = preprocessor.transform(engineer_flow_features(val_df))

    out_dir = settings.if_model_dir
    trained = train_isolation_forest(
        X_benign_train=X_benign_train,
        output_dir=out_dir,
        contamination=target_benign_fpr,
        n_estimators=200,
        random_state=random_state,
    )
    payload = trained["payload"]
    if_model = payload["model"]
    low_ref, high_ref = payload["low_ref"], payload["high_ref"]

    # Calibrate threshold strictly using Benign validation samples to achieve target FPR
    t_inf = time.perf_counter()
    val_scores = _normalize_scores(if_model, X_val, low_ref, high_ref)
    val_inf_ms = ((time.perf_counter() - t_inf) * 1000.0) / max(len(X_val), 1)

    val_cats = val_df["attack_category"].to_numpy()
    benign_val_scores = val_scores[val_cats == "Benign"]
    attack_val_scores = val_scores[val_cats != "Benign"]

    calibrated_threshold = float(np.quantile(benign_val_scores, 1.0 - target_benign_fpr))
    benign_baseline_profile = _compute_benign_baseline_profile(benign_train_df)
    payload["calibrated_threshold"] = round(calibrated_threshold, 4)
    payload["benign_baseline_profile"] = benign_baseline_profile
    joblib.dump(payload, out_dir / "model.joblib")
    joblib.dump(payload, out_dir / "if_model.joblib")
    (out_dir / "baseline_profile.json").write_text(
        json.dumps(benign_baseline_profile, indent=2), encoding="utf-8"
    )
    artifact_sha256 = _sha256_file(out_dir / "model.joblib")

    per_category_detection = {}
    for cat in ATTACK_CATEGORIES:
        mask = val_cats == cat
        if np.any(mask):
            flagged = float(np.mean(val_scores[mask] >= calibrated_threshold))
            per_category_detection[cat] = {
                "support": int(np.sum(mask)),
                "flagged_rate": round(flagged, 4),
                "mean_anomaly_score": round(float(np.mean(val_scores[mask])), 4),
                "p95_anomaly_score": round(float(np.percentile(val_scores[mask], 95)), 4),
            }

    metadata = {
        "model_name": "isolation_forest",
        "model_version": f"if-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M')}",
        "algorithm": "IsolationForest",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "trained_exclusively_on_benign": True,
        "benign_train_samples": int(len(X_benign_train)),
        "preprocessing_artifact": str(settings.preprocessing_dir / "preprocessing_pipeline.joblib"),
        "target_benign_fpr": target_benign_fpr,
        "calibrated_threshold": round(calibrated_threshold, 4),
        "normalization_bounds": {"low_ref_p5": low_ref, "high_ref_p99": high_ref},
        "training_time_sec": trained["training_time_sec"],
        "val_inference_ms_per_flow": round(val_inf_ms, 5),
        "model_size_mb": trained["model_size_mb"],
        "validation_evaluation": {
            "benign_false_positive_rate": round(float(np.mean(benign_val_scores >= calibrated_threshold)), 4),
            "overall_attack_detection_rate": round(float(np.mean(attack_val_scores >= calibrated_threshold)), 4),
            "benign_score_summary": {
                "mean": round(float(np.mean(benign_val_scores)), 4),
                "median": round(float(np.median(benign_val_scores)), 4),
                "p95": round(float(np.percentile(benign_val_scores, 95)), 4),
            },
            "attack_score_summary": {
                "mean": round(float(np.mean(attack_val_scores)), 4),
                "median": round(float(np.median(attack_val_scores)), 4),
                "p95": round(float(np.percentile(attack_val_scores, 95)), 4),
            },
            "per_category_anomaly_rate": per_category_detection,
        },
        "benign_baseline_profile": benign_baseline_profile,
        "artifact_sha256": artifact_sha256,
        "artifact_path": trained["artifact_path"],
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = run_isolation_forest_training()
    print(json.dumps(meta["validation_evaluation"], indent=2))
