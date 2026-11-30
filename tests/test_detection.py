"""Tests for rules engine, hybrid detection engine, and SHAP explainability."""

from __future__ import annotations

import pandas as pd

from config.constants import ATTACK_CATEGORIES
from src.detection.hybrid_engine import HybridDetectionEngine
from src.detection.rules_engine import evaluate_traffic_rules


def test_rules_engine_flags_flood_and_mirai_patterns() -> None:
    flood_flow = {
        "Flow Packets/s": 4500.0,
        "Flow Bytes/s": 2_500_000.0,
        "SYN Flag Count": 6,
        "ACK Flag Count": 0,
        "Dst Port": 80,
        "Protocol": 6,
    }
    res = evaluate_traffic_rules(flood_flow)
    assert "VOLUMETRIC_FLOOD_RATE" in res.rule_hits
    assert "SYN_FLOOD_IMBALANCE" in res.rule_hits
    assert res.score_boost > 0

    mirai_flow = {
        "Flow Packets/s": 120.0,
        "Dst Port": 2323,
        "Protocol": 17,
    }
    res_m = evaluate_traffic_rules(mirai_flow)
    assert "MIRAI_BOTNET_PORT_OR_GRE" in res_m.rule_hits


def test_hybrid_engine_inference_and_shap_explanations() -> None:
    engine = HybridDetectionEngine()
    expected_dim = getattr(engine.classifier.model, "n_features_in_", None)
    assert expected_dim is None or expected_dim == len(engine.classifier.feature_names)

    sample = pd.read_csv("data/samples/ciciot2023_test_replay_mixed.csv", nrows=12)
    results = engine.analyze_batch(sample, compute_shap_for_benign=True)
    assert len(results) == len(sample)
    valid_categories = set(ATTACK_CATEGORIES) | {"Unclassified Anomaly"}
    valid_statuses = {
        "Normal Traffic",
        "Classified Attack",
        "Unclassified Anomaly — Requires Investigation",
        "Uncertain Prediction",
    }
    for r in results:
        assert r.predicted_category in valid_categories
        assert r.detection_status in valid_statuses
        assert 0.0 <= r.confidence <= 1.0
        assert 0.0 <= r.anomaly_score <= 1.0
        assert 0.0 <= r.hybrid_score <= 1.0
        assert isinstance(r.evidence_summary, str) and len(r.evidence_summary) > 10
        assert isinstance(r.shap_explanation, list) and len(r.shap_explanation) > 0
