"""Phase 3.1 Pre-training validation, fold assignment persistence, and cross-split collision audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config.constants import ATTACK_CATEGORIES
from config.settings import get_settings
from src import get_logger
from src.data.cleaner import NON_FEATURE_COLUMNS
from src.data.feature_engineering import engineer_flow_features, load_preprocessing_artifacts

logger = get_logger(__name__)


def run_pre_training_validation() -> Dict[str, Any]:
    """Validate splits, manifest, preprocessing pipeline, StratifiedGroupKFold reproducibility, and cross-split collisions."""
    settings = get_settings()
    proc = settings.processed_data_dir

    cleaned_path = proc / "cleaned_dataset.parquet"
    train_path = proc / "train.parquet"
    val_path = proc / "validation.parquet"
    test_path = proc / "test.parquet"
    manifest_path = proc / "feature_manifest.json"
    prep_path = settings.preprocessing_dir / "preprocessing_pipeline.joblib"

    for p in (cleaned_path, train_path, val_path, test_path, manifest_path, prep_path):
        if not p.exists():
            raise FileNotFoundError(f"Required Phase 2 artifact missing: {p}")

    full_df = pd.read_parquet(cleaned_path)
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prep_payload = load_preprocessing_artifacts(prep_path)
    preprocessor = prep_payload["preprocessor"]

    # 1. Column & target validation
    if list(train_df.columns) != list(val_df.columns) or list(train_df.columns) != list(test_df.columns):
        raise ValueError("Column mismatch across train, validation, and test Parquet splits.")

    total_split_rows = len(train_df) + len(val_df) + len(test_df)
    if total_split_rows != len(full_df):
        raise ValueError(f"Split row sum ({total_split_rows}) != cleaned_dataset ({len(full_df)}).")

    for name, part in (("train", train_df), ("validation", val_df), ("test", test_df)):
        cats = set(part["attack_category"].dropna().unique())
        if cats != set(ATTACK_CATEGORIES):
            raise ValueError(f"{name} split missing canonical categories: {set(ATTACK_CATEGORIES) - cats}")

    # 2. Verify StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42) and save 7 fold assignments
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
    folds = list(splitter.split(full_df, full_df["attack_category"], groups=full_df["Src IP"]))
    if len(folds) != 7:
        raise RuntimeError(f"Expected 7 folds, got {len(folds)}")

    fold_records: List[Dict[str, Any]] = []
    ip_to_fold: Dict[str, int] = {}
    for fold_idx, (_, test_idx) in enumerate(folds):
        split_role = "train" if fold_idx < 5 else ("validation" if fold_idx == 5 else "test")
        fold_ips = full_df.iloc[test_idx]["Src IP"].unique().tolist()
        for ip in fold_ips:
            ip_to_fold[str(ip)] = fold_idx
        fold_records.append(
            {
                "fold_id": fold_idx,
                "assigned_split": split_role,
                "row_count": int(len(test_idx)),
                "unique_src_ips": int(len(fold_ips)),
                "class_counts": {
                    str(k): int(v)
                    for k, v in full_df.iloc[test_idx]["attack_category"].value_counts().to_dict().items()
                },
            }
        )

    # Confirm exact parity with saved train/validation/test Src IPs
    repro_train_ips = {ip for ip, f in ip_to_fold.items() if f < 5}
    repro_val_ips = {ip for ip, f in ip_to_fold.items() if f == 5}
    repro_test_ips = {ip for ip, f in ip_to_fold.items() if f == 6}
    assert repro_train_ips == set(train_df["Src IP"].unique()), "Train fold IPs mismatch!"
    assert repro_val_ips == set(val_df["Src IP"].unique()), "Validation fold IPs mismatch!"
    assert repro_test_ips == set(test_df["Src IP"].unique()), "Test fold IPs mismatch!"

    fold_assignments_path = proc / "fold_assignments.json"
    fold_assignments_path.write_text(
        json.dumps(
            {
                "splitter": "StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)",
                "groups_column": "Src IP",
                "target_column": "attack_category",
                "folds": fold_records,
                "src_ip_to_fold": ip_to_fold,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3. Verify preprocessing transforms all 3 splits cleanly with zero NaN/Inf and zero leakage
    X_tr_eng = engineer_flow_features(train_df)
    X_va_eng = engineer_flow_features(val_df)
    X_te_eng = engineer_flow_features(test_df)

    forbidden = {
        "Flow ID", "Src IP", "Dst IP", "Timestamp", "source_session",
        "Label", "Category", "Attack Name", "original_label",
        "attack_category", "raw_label", "target_category", "Protocol",
    }
    if set(X_tr_eng.columns) & forbidden:
        raise AssertionError(f"Leakage columns in engineered input: {set(X_tr_eng.columns) & forbidden}")
    if list(X_tr_eng.columns) != list(manifest["selected_features"]):
        raise ValueError("Engineered columns do not match feature_manifest.json selected_features.")

    M_tr = preprocessor.transform(X_tr_eng)
    M_va = preprocessor.transform(X_va_eng)
    M_te = preprocessor.transform(X_te_eng)
    for split_name, mat in (("train", M_tr), ("validation", M_va), ("test", M_te)):
        if mat.shape[1] != 46:
            raise ValueError(f"Expected 46 preprocessed columns in {split_name}, got {mat.shape[1]}")
        if not np.all(np.isfinite(mat)):
            raise ValueError(f"Non-finite values detected after preprocessing in {split_name}.")

    # 4. Investigate the 6 cross-split identical feature-vector collisions
    num_cols = [
        c
        for c in full_df.columns
        if c not in NON_FEATURE_COLUMNS and pd.api.types.is_numeric_dtype(full_df[c])
    ]
    tr_copy = train_df.copy()
    va_copy = val_df.copy()
    te_copy = test_df.copy()
    tr_copy["_split"] = "train"
    va_copy["_split"] = "validation"
    te_copy["_split"] = "test"
    tr_copy["_hash"] = pd.util.hash_pandas_object(tr_copy[num_cols], index=False)
    va_copy["_hash"] = pd.util.hash_pandas_object(va_copy[num_cols], index=False)
    te_copy["_hash"] = pd.util.hash_pandas_object(te_copy[num_cols], index=False)

    h_tr = set(tr_copy["_hash"].tolist())
    h_va = set(va_copy["_hash"].tolist())
    h_te = set(te_copy["_hash"].tolist())
    collision_hashes = (h_tr & h_va) | (h_tr & h_te) | (h_va & h_te)

    combined_splits = pd.concat([tr_copy, va_copy, te_copy], ignore_index=True)
    coll_df = combined_splits[combined_splits["_hash"].isin(collision_hashes)]
    collision_details: List[Dict[str, Any]] = []
    for h_val, grp in coll_df.groupby("_hash"):
        splits_present = sorted(grp["_split"].unique().tolist())
        cats_present = {str(k): int(v) for k, v in grp["attack_category"].value_counts().to_dict().items()}
        orig_present = {str(k): int(v) for k, v in grp["original_label"].value_counts().to_dict().items()}
        collision_details.append(
            {
                "feature_hash": str(h_val),
                "total_records": int(len(grp)),
                "splits_present": splits_present,
                "records_per_split": {str(k): int(v) for k, v in grp["_split"].value_counts().to_dict().items()},
                "canonical_classes": cats_present,
                "original_labels": orig_present,
                "conflicting_labels": len(cats_present) > 1,
                "sample_signature": {
                    "Src Port": int(grp["Src Port"].iloc[0]),
                    "Dst Port": int(grp["Dst Port"].iloc[0]),
                    "Protocol": float(grp["Protocol"].iloc[0]),
                    "Flow Duration": float(grp["Flow Duration"].iloc[0]),
                    "Total Fwd Packet": float(grp["Total Fwd Packet"].iloc[0]),
                },
            }
        )

    collisions_report = {
        "cross_split_pair_counts": {
            "train_val": int(len(h_tr & h_va)),
            "train_test": int(len(h_tr & h_te)),
            "val_test": int(len(h_va & h_te)),
        },
        "distinct_collision_feature_vectors": len(collision_details),
        "collisions": collision_details,
    }
    collisions_path = proc / "cross_split_collisions_report.json"
    collisions_path.write_text(json.dumps(collisions_details_payload := collisions_report, indent=2), encoding="utf-8")

    summary = {
        "status": "PASSED",
        "train_shape": list(M_tr.shape),
        "validation_shape": list(M_va.shape),
        "test_shape": list(M_te.shape),
        "transformed_feature_names_count": len(prep_payload["transformed_feature_names"]),
        "class_order": prep_payload["class_names"],
        "fold_assignments_saved": str(fold_assignments_path),
        "cross_split_collisions_saved": str(collisions_path),
        "distinct_collision_vectors": len(collision_details),
        "pair_collisions": collisions_details_payload["cross_split_pair_counts"],
    }
    logger.info("Pre-training validation PASSED: %s", summary)
    return summary


if __name__ == "__main__":
    res = run_pre_training_validation()
    print(json.dumps(res, indent=2))
