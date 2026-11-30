"""Supervised multiclass classifier inference wrapper for Random Forest and XGBoost."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from config.constants import ATTACK_CATEGORIES
from config.settings import get_settings
from src.data.feature_engineering import engineer_flow_features, load_preprocessing_artifacts


class SupervisedClassifier:
    """Loads saved preprocessing pipeline and Random Forest or XGBoost artifacts for inference."""

    def __init__(
        self,
        model_name: str = "random_forest",
        preprocessing_path: Path | None = None,
        model_path: Path | None = None,
    ) -> None:
        settings = get_settings()
        prep_file = preprocessing_path or (
            settings.preprocessing_dir / "preprocessing_pipeline.joblib"
        )
        prep_payload = load_preprocessing_artifacts(prep_file)

        self.preprocessor = prep_payload["preprocessor"]
        self.class_names: List[str] = list(prep_payload["class_names"])
        self.feature_names: List[str] = list(prep_payload["transformed_feature_names"])
        self.model_name = model_name
        self.metadata: Dict[str, Any] = {}

        if model_name == "xgboost":
            xgb_dir = settings.xgb_model_dir
            json_file = model_path or (xgb_dir / "model.json")
            meta_file = xgb_dir / "metadata.json"
            if meta_file.exists():
                self.metadata = json.loads(meta_file.read_text(encoding="utf-8"))
            if json_file.exists() and json_file.suffix == ".json":
                clf = XGBClassifier()
                clf.load_model(str(json_file))
                self.model = clf
                self.model_path = str(json_file)
            else:
                fallback = model_path or (xgb_dir / "xgb_model.joblib")
                self.model = joblib.load(fallback)
                self.model_path = str(fallback)
        else:
            rf_dir = settings.rf_model_dir
            rf_file = model_path or (rf_dir / "model.joblib")
            if not rf_file.exists():
                rf_file = rf_dir / "rf_model.joblib"
            meta_file = rf_dir / "metadata.json"
            if meta_file.exists():
                self.metadata = json.loads(meta_file.read_text(encoding="utf-8"))
            self.model = joblib.load(rf_file)
            self.model_path = str(rf_file)

        if self.class_names != list(ATTACK_CATEGORIES):
            raise ValueError(f"Unexpected class order in preprocessing artifact: {self.class_names}")

        expected_n = getattr(self.model, "n_features_in_", len(self.feature_names))
        if int(expected_n) != len(self.feature_names):
            raise ValueError(
                f"Feature dimension mismatch for {model_name}: model expects {expected_n}, "
                f"preprocessing outputs {len(self.feature_names)}."
            )

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """Engineer flow features and apply the fitted preprocessing pipeline."""
        engineered = engineer_flow_features(df)
        matrix = self.preprocessor.transform(engineered)
        return engineered, matrix

    def predict_from_matrix(self, X: np.ndarray) -> Tuple[List[str], np.ndarray]:
        """Predict canonical class labels and probability matrix aligned to ATTACK_CATEGORIES."""
        probs = np.asarray(self.model.predict_proba(X), dtype=np.float64)
        if probs.shape[1] != len(self.class_names):
            raise ValueError(
                f"Probability output shape {probs.shape} does not match {len(self.class_names)} classes."
            )
        indices = np.argmax(probs, axis=1)
        labels = [self.class_names[int(idx)] for idx in indices]
        return labels, probs

    def predict(self, df: pd.DataFrame) -> List[Dict[str, object]]:
        """Run end-to-end prediction for a batch DataFrame of raw traffic flows."""
        _, X = self.transform(df)
        labels, probs = self.predict_from_matrix(X)
        results: List[Dict[str, object]] = []
        for idx, label in enumerate(labels):
            row_probs = probs[idx]
            prob_map = {
                cls: float(row_probs[c_i]) for c_i, cls in enumerate(self.class_names)
            }
            results.append(
                {
                    "predicted_category": label,
                    "confidence": float(np.max(row_probs)),
                    "probabilities": prob_map,
                }
            )
        return results
