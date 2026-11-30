"""Tests for Phase 3 artifacts, classifiers, Isolation Forest, hybrid outcomes, and XAI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config.constants import ATTACK_CATEGORIES
from config.settings import get_settings
from src.detection.anomaly_detector import AnomalyDetector
from src.detection.classifier import SupervisedClassifier
from src.detection.explainer import FlowExplainer
from src.detection.hybrid_engine import HybridDetectionEngine


def test_saved_phase3_artifacts_exist() -> None:
    settings = get_settings()
    expected_files = [
        settings.rf_model_dir / "model.joblib",
        settings.rf_model_dir / "metadata.json",
        settings.xgb_model_dir / "model.json",
        settings.xgb_model_dir / "metadata.json",
        settings.if_model_dir / "model.joblib",
        settings.if_model_dir / "metadata.json",
        settings.models_dir / "hybrid" / "hybrid_config.json",
        settings.models_dir / "classification_report.json",
        settings.models_dir / "performance_report.json",
        settings.models_dir / "evaluation_report.json",
        settings.models_dir / "confusion_matrix.png",
        settings.models_dir / "normalized_confusion_matrix.png",
        settings.models_dir / "class_metrics.csv",
        settings.models_dir / "model_comparison.csv",
        settings.models_dir / "feature_importance.csv",
    ]
    for path in expected_files:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty artifact: {path}"


def test_fixed_class_encoding_and_finite_probabilities() -> None:
    sample = pd.read_csv("data/samples/ciciot2023_test_replay_mixed.csv", nrows=24)
    for model_name in ("random_forest", "xgboost"):
        clf = SupervisedClassifier(model_name=model_name)
        assert clf.class_names == list(ATTACK_CATEGORIES)
        assert len(clf.feature_names) == 46
        _, X = clf.transform(sample)
        assert X.shape == (len(sample), 46)
        assert np.all(np.isfinite(X))

        labels, probs = clf.predict_from_matrix(X)
        assert probs.shape == (len(sample), len(ATTACK_CATEGORIES))
        assert np.all(np.isfinite(probs))
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
        assert all(lbl in ATTACK_CATEGORIES for lbl in labels)


def test_feature_ordering_parity_on_shuffled_columns() -> None:
    sample = pd.read_csv("data/samples/ciciot2023_test_replay_mixed.csv", nrows=16)
    shuffled_cols = list(reversed(sample.columns.tolist()))
    shuffled = sample[shuffled_cols].copy()

    for model_name in ("random_forest", "xgboost"):
        clf = SupervisedClassifier(model_name=model_name)
        _, probs_orig = clf.predict_from_matrix(clf.transform(sample)[1])
        _, probs_shuf = clf.predict_from_matrix(clf.transform(shuffled)[1])
        assert np.allclose(probs_orig, probs_shuf, atol=1e-6)

    det = AnomalyDetector()
    scores_orig = [r["anomaly_score"] for r in det.score(sample)]
    scores_shuf = [r["anomaly_score"] for r in det.score(shuffled)]
    assert np.allclose(scores_orig, scores_shuf, atol=1e-6)


def test_isolation_forest_calibration_and_bounds() -> None:
    det = AnomalyDetector()
    assert 0.0 < det.calibrated_threshold < 1.0

    benign_df = pd.read_csv("data/samples/ciciot2023_test_replay_benign.csv", nrows=30)
    mixed_df = pd.read_csv("data/samples/ciciot2023_test_replay_mixed.csv", nrows=30)
    for df in (benign_df, mixed_df):
        out = det.score(df)
        assert len(out) == len(df)
        for rec in out:
            assert 0.0 <= rec["anomaly_score"] <= 1.0
            assert isinstance(rec["is_anomalous"], bool)


def test_hybrid_engine_all_four_outcomes(monkeypatch) -> None:
    engine = HybridDetectionEngine(
        confidence_threshold=0.60,
        anomaly_threshold=0.80,
        critical_threshold=0.80,
        attack_probability_gate=0.85,
    )
    sample = pd.read_csv("data/samples/ciciot2023_test_replay_mixed.csv", nrows=4).copy()
    # Neutralize deterministic rules so Outcome 4 ("Uncertain Prediction") is reachable
    sample["Flow Packets/s"] = 5.0
    sample["Flow Bytes/s"] = 400.0
    sample["SYN Flag Count"] = 1
    sample["ACK Flag Count"] = 1
    sample["Dst Port"] = 443
    sample["Protocol"] = 6
    sample["Protocol Name"] = "TCP"

    # Row 0: Benign + Low anomaly -> Normal Traffic
    # Row 1: Benign + High anomaly -> Unclassified Anomaly — Requires Investigation
    # Row 2: DoS high attack probability (0.95 >= 0.85) -> Classified Attack
    # Row 3: DoS weak attack probability (0.55 < 0.85) + Low anomaly + no rules -> Uncertain Prediction (suppressed from alerts)
    probs_mock = np.array(
        [
            [0.92, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
            [0.88, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01],
            [0.05, 0.85, 0.03, 0.02, 0.02, 0.01, 0.01, 0.01],
            [0.45, 0.28, 0.08, 0.05, 0.05, 0.03, 0.03, 0.03],
        ],
        dtype=np.float64,
    )
    labels_mock = ["Benign", "Benign", "DoS", "DoS"]
    anom_mock = np.array([0.15, 0.90, 0.20, 0.25], dtype=np.float64)

    monkeypatch.setattr(engine.classifier, "predict_from_matrix", lambda X: (labels_mock, probs_mock))
    monkeypatch.setattr(engine.anomaly_detector, "score_from_matrix", lambda X: anom_mock)

    results = engine.analyze_batch(sample, compute_shap_for_benign=False)
    assert len(results) == 4

    assert results[0].detection_status == "Normal Traffic"
    assert results[0].predicted_category == "Benign"
    assert results[0].is_malicious is False

    assert results[1].detection_status == "Unclassified Anomaly — Requires Investigation"
    assert results[1].predicted_category == "Unclassified Anomaly"
    assert results[1].is_malicious is True
    assert "Not forced into an attack category" in results[1].evidence_summary

    assert results[2].detection_status == "Classified Attack"
    assert results[2].predicted_category == "DoS"
    assert results[2].is_malicious is True

    assert results[3].detection_status == "Uncertain Prediction"
    assert results[3].predicted_category == "DoS"
    assert results[3].is_malicious is False


def test_explainer_shap_and_fallback() -> None:
    clf = SupervisedClassifier(model_name="random_forest")
    sample = pd.read_csv("data/samples/ciciot2023_test_replay_mixed.csv", nrows=3)
    eng_df, X = clf.transform(sample)
    explainer = FlowExplainer(
        model=clf.model,
        feature_names=clf.feature_names,
        class_names=clf.class_names,
        model_name="random_forest",
    )

    global_imp = explainer.get_global_feature_importance(top_k=10)
    assert len(global_imp) == 10
    assert all(np.isfinite(item["importance"]) for item in global_imp)

    shap_out = explainer.explain_instance(X[0], 1, eng_df.iloc[0].to_dict(), top_k=5, use_shap=True)
    assert len(shap_out) == 5
    assert all(np.isfinite(item["shap_value"]) for item in shap_out)

    fallback_out = explainer.explain_instance(X[0], 1, eng_df.iloc[0].to_dict(), top_k=5, use_shap=False)
    assert len(fallback_out) == 5
    assert all(item["method"] == "lightweight_importance_fallback" for item in fallback_out)


def test_hybrid_config_selection_matches_validation() -> None:
    cfg = json.loads(Path("models/hybrid/hybrid_config.json").read_text(encoding="utf-8"))
    perf = json.loads(Path("models/performance_report.json").read_text(encoding="utf-8"))
    assert cfg["selected_classifier"] == perf["recommended_classifier"]
    assert cfg["confidence_threshold"] == perf["tuned_thresholds"]["confidence_threshold"]
    assert cfg["anomaly_threshold"] == perf["tuned_thresholds"]["anomaly_threshold"]
