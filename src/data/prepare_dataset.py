"""Phase 2.2 end-to-end data preparation pipeline (no Phase 3 model training)."""

from __future__ import annotations

import json
from typing import Any, Dict

import pandas as pd

from config.constants import ATTACK_CATEGORIES
from config.settings import get_settings
from src import get_logger
from src.data.cleaner import prepare_split_datasets, run_chunked_cleaning
from src.data.feature_engineering import (
    audit_and_select_features,
    build_preprocessing_pipeline,
    encode_target_labels,
    engineer_flow_features,
    save_preprocessing_artifacts,
)
from src.data.inspect_dataset import inspect_ciciot_dataset
from src.data.visualizations import generate_phase2_visualizations

logger = get_logger(__name__)


def run_phase2_pipeline(chunksize: int = 25_000, resume: bool = False) -> Dict[str, Any]:
    """Execute Phase 2.2: Inspect -> Align & Clean -> Feature Manifest -> 70/15/15 Split -> Fit Preprocessor (Train Only) -> Visualize."""
    settings = get_settings()
    settings.ensure_directories()

    logger.info("Step 1/6: Inspecting raw CICIoT2023 CSV files...")
    profile = inspect_ciciot_dataset(output_dir=settings.processed_data_dir, chunksize=chunksize)

    logger.info("Step 2/6: Aligning schemas, cleaning chunks, checking duplicates & mapping labels...")
    cleaning_report = run_chunked_cleaning(
        output_dir=settings.processed_data_dir,
        chunksize=chunksize,
        resume=resume,
    )

    full_df = pd.read_parquet(cleaning_report["artifacts"]["cleaned_dataset_parquet"])
    dev_df = pd.read_parquet(cleaning_report["artifacts"]["dev_sample_parquet"])

    logger.info("Step 3/6: Auditing retained features and generating feature_manifest.json...")
    feature_report = audit_and_select_features(
        full_df,
        constant_columns=cleaning_report.get("constant_columns", []),
        output_dir=settings.processed_data_dir,
    )

    logger.info("Step 4/6: Creating reproducible stratified 70/15/15 train/validation/test splits...")
    train_df, val_df, test_df, split_summary = prepare_split_datasets(
        full_df, output_dir=settings.processed_data_dir, random_state=42
    )

    logger.info("Step 5/6: Fitting leakage-safe preprocessing pipeline ONLY on train.parquet...")
    X_train_eng = engineer_flow_features(train_df)
    X_val_eng = engineer_flow_features(val_df)
    X_test_eng = engineer_flow_features(test_df)

    # Default unscaled (tree-friendly) median imputation + missingness indicators
    preprocessor = build_preprocessing_pipeline(scale_numeric=False)
    X_train_mat = preprocessor.fit_transform(X_train_eng)
    X_val_mat = preprocessor.transform(X_val_eng)
    X_test_mat = preprocessor.transform(X_test_eng)

    class_order = [c for c in ATTACK_CATEGORIES if c in set(train_df["attack_category"].unique())]
    _, class_names = encode_target_labels(train_df["attack_category"], class_order)
    prep_path = save_preprocessing_artifacts(
        preprocessor, class_names, settings.preprocessing_dir
    )

    logger.info("Step 6/6: Generating exploratory visualizations...")
    viz_paths = generate_phase2_visualizations(
        profile=profile,
        dev_df=dev_df,
        output_dir=settings.processed_data_dir / "visualizations",
    )

    return {
        "profile": profile,
        "cleaning_report": cleaning_report,
        "feature_report": feature_report,
        "split_summary": split_summary,
        "preprocessing_artifact": str(prep_path),
        "transformed_shapes": {
            "train": list(X_train_mat.shape),
            "validation": list(X_val_mat.shape),
            "test": list(X_test_mat.shape),
        },
        "visualizations": [str(p) for p in viz_paths],
    }


if __name__ == "__main__":
    out = run_phase2_pipeline(resume=False)
    print(
        json.dumps(
            {
                "files_inspected": out["profile"]["file_count"],
                "raw_rows": out["profile"]["total_rows"],
                "cleaned_rows": out["cleaning_report"]["final_cleaned_rows"],
                "duplicates_removed": out["cleaning_report"]["duplicate_rows_removed"],
                "conflicting_rows_preserved": out["cleaning_report"]["feature_duplicate_conflicting_rows_preserved"],
                "train_shape": out["transformed_shapes"]["train"],
                "val_shape": out["transformed_shapes"]["validation"],
                "test_shape": out["transformed_shapes"]["test"],
                "preprocessing_pipeline": out["preprocessing_artifact"],
            },
            indent=2,
        )
    )
