"""Hybrid detection engine integrating supervised classifier, Isolation Forest, rules, and XAI."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.constants import CATEGORY_BASE_SEVERITY
from config.settings import get_settings
from src.detection.anomaly_detector import AnomalyDetector
from src.detection.classifier import SupervisedClassifier
from src.detection.explainer import FlowExplainer, build_human_evidence
from src.detection.rules_engine import evaluate_traffic_rules
from src.services.device_service import classify_ip_asset


@dataclass
class DetectionResult:
    """Structured hybrid detection output for one analysed network flow."""

    predicted_category: str
    model_probability: float
    confidence: float
    anomaly_score: float
    anomaly_status: str
    detection_status: str
    risk_level: str
    severity: str
    hybrid_score: float
    is_malicious: bool
    supporting_feature_evidence: str
    evidence_summary: str
    detection_timestamp: str
    shap_explanation: List[Dict[str, Any]]
    rule_hits: List[str]
    model_version: str
    inference_ms: float
    attack_probability: float = 0.0


class HybridDetectionEngine:
    """Combines supervised classification, Isolation Forest anomaly detection, rules, and SHAP."""

    def __init__(
        self,
        classifier_name: str | None = None,
        confidence_threshold: float | None = None,
        anomaly_threshold: float | None = None,
        critical_threshold: float | None = None,
        attack_probability_gate: float | None = None,
    ) -> None:
        settings = get_settings()
        hybrid_cfg = self._load_hybrid_config(settings.models_dir)

        selected_name = (
            classifier_name
            or hybrid_cfg.get("selected_classifier")
            or self._resolve_best_classifier(settings.models_dir)
        )
        self.classifier = SupervisedClassifier(model_name=selected_name)
        self.anomaly_detector = AnomalyDetector()
        self.explainer = FlowExplainer(
            model=self.classifier.model,
            feature_names=self.classifier.feature_names,
            class_names=self.classifier.class_names,
            model_name=selected_name,
        )

        self.confidence_threshold = float(
            confidence_threshold
            if confidence_threshold is not None
            else hybrid_cfg.get("confidence_threshold", settings.classifier_confidence_threshold)
        )
        self.attack_probability_gate = float(
            attack_probability_gate
            if attack_probability_gate is not None
            else hybrid_cfg.get("attack_probability_gate", settings.attack_probability_gate)
        )
        self.anomaly_threshold = float(
            anomaly_threshold
            if anomaly_threshold is not None
            else hybrid_cfg.get(
                "anomaly_threshold",
                self.anomaly_detector.calibrated_threshold or settings.anomaly_score_threshold,
            )
        )
        self.critical_threshold = float(
            critical_threshold
            if critical_threshold is not None
            else hybrid_cfg.get("critical_threshold", settings.hybrid_critical_threshold)
        )
        self.model_version = hybrid_cfg.get(
            "hybrid_version", f"hybrid-{selected_name}+if+rules-v2"
        )

    @staticmethod
    def _load_hybrid_config(models_dir: Path) -> Dict[str, Any]:
        cfg_file = models_dir / "hybrid" / "hybrid_config.json"
        if cfg_file.exists():
            try:
                return json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    @staticmethod
    def _resolve_best_classifier(models_dir: Path) -> str:
        eval_file = models_dir / "evaluation_report.json"
        if eval_file.exists():
            try:
                data = json.loads(eval_file.read_text(encoding="utf-8"))
                best = data.get("recommended_classifier")
                if best in {"random_forest", "xgboost"}:
                    return best
            except Exception:
                pass
        if (models_dir / "random_forest" / "model.joblib").exists():
            return "random_forest"
        return "xgboost"

    def _compute_risk_level(
        self,
        category: str,
        detection_status: str,
        hybrid_score: float,
        model_prob: float = 0.0,
        anom_score: float = 0.0,
        has_rule_hits: bool = False,
        is_local_asset: bool = True,
    ) -> str:
        """Compute severity from classification prior, class confidence, anomaly score, rules, and asset scope."""
        if detection_status == "Normal Traffic":
            return "Info"
        if detection_status == "Unclassified Anomaly — Requires Investigation":
            if anom_score >= 0.90 and is_local_asset:
                return "High"
            return "Medium" if anom_score >= 0.75 else "Low"
        if detection_status == "Uncertain Prediction":
            return "Medium" if hybrid_score >= 0.55 else "Low"

        base_boost = {
            "DDoS": 0.08,
            "Mirai": 0.08,
            "DoS": 0.06,
            "Web-based": 0.04,
            "Brute Force": 0.04,
            "Spoofing": 0.04,
            "Reconnaissance": -0.04,
        }.get(category, 0.0)

        # Blend hybrid attack probability, single-class certainty, anomaly deviation, and local asset importance
        severity_index = (
            0.40 * hybrid_score
            + 0.30 * model_prob
            + 0.25 * anom_score
            + (0.10 if has_rule_hits else 0.0)
            + (0.05 if is_local_asset else -0.08)
            + base_boost
        )

        # Critical requires both high composite evidence and corroborating anomaly/confidence/rules
        corroborated = anom_score >= 0.75 or model_prob >= 0.55 or has_rule_hits
        if severity_index >= 0.78 and corroborated and (is_local_asset or anom_score >= 0.85):
            return "Critical"
        if severity_index >= 0.62:
            return "High"
        if severity_index >= 0.42:
            return "Medium"
        return "Low"

    def analyze_batch(
        self,
        df: pd.DataFrame,
        compute_shap_for_benign: bool = False,
    ) -> List[DetectionResult]:
        """Run hybrid threat detection across a DataFrame of traffic flows."""
        if df.empty:
            return []

        start = time.perf_counter()
        engineered_df, X = self.classifier.transform(df)
        labels, probs = self.classifier.predict_from_matrix(X)
        anomaly_scores = self.anomaly_detector.score_from_matrix(X)
        total_batch_ms = (time.perf_counter() - start) * 1000.0
        per_flow_ms = total_batch_ms / max(len(df), 1)
        now_iso = datetime.now(timezone.utc).isoformat()

        results: List[DetectionResult] = []
        raw_records = df.to_dict(orient="records")
        eng_records = engineered_df.to_dict(orient="records")
        benign_idx = self.classifier.class_names.index("Benign")

        for idx in range(len(df)):
            raw_row = raw_records[idx]
            eng_row = eng_records[idx]
            merged_flow = {**eng_row, **raw_row}

            pred_cat = labels[idx]
            row_probs = probs[idx]
            pred_idx = int(np.argmax(row_probs))
            model_prob = float(row_probs[pred_idx])
            anom_score = float(anomaly_scores[idx])

            if anom_score >= max(self.anomaly_threshold + 0.15, 0.80):
                anomaly_status = "Highly Anomalous"
            elif anom_score >= self.anomaly_threshold:
                anomaly_status = "Anomalous"
            else:
                anomaly_status = "Normal"

            rule_eval = evaluate_traffic_rules(merged_flow)
            attack_prob = float(1.0 - row_probs[benign_idx])
            hybrid_score = float(
                np.clip(
                    0.60 * attack_prob + 0.25 * anom_score + rule_eval.score_boost,
                    0.0,
                    1.0,
                )
            )

            # Distinct 4-outcome hybrid decision logic:
            # 1) Normal Traffic: Benign + Normal anomaly score
            # 2) Unclassified Anomaly: Benign + Anomalous Isolation Forest score (do NOT force an attack label)
            # 3) Classified Attack: Attack label supported by attack_probability >= gate OR anomaly/rules
            # 4) Uncertain Prediction: Weak attack lean without strong confidence, anomaly, or rule corroboration
            if pred_cat == "Benign":
                if anom_score >= self.anomaly_threshold:
                    final_cat = "Unclassified Anomaly"
                    detection_status = "Unclassified Anomaly — Requires Investigation"
                    is_malicious = True
                else:
                    final_cat = "Benign"
                    detection_status = "Normal Traffic"
                    is_malicious = False
            else:
                if (
                    attack_prob >= self.attack_probability_gate
                    or anom_score >= self.anomaly_threshold
                    or bool(rule_eval.rule_hits)
                ):
                    final_cat = pred_cat
                    detection_status = "Classified Attack"
                    is_malicious = True
                else:
                    final_cat = pred_cat
                    detection_status = "Uncertain Prediction"
                    is_malicious = False

            src_ip = str(raw_row.get("Src IP", raw_row.get("source_ip", "")))
            dst_port = int(float(raw_row.get("Dst Port", raw_row.get("destination_port", 0)) or 0))
            asset_info = classify_ip_asset(src_ip, dst_port)

            risk_level = self._compute_risk_level(
                final_cat,
                detection_status,
                hybrid_score,
                model_prob=model_prob,
                anom_score=anom_score,
                has_rule_hits=bool(rule_eval.rule_hits),
                is_local_asset=bool(asset_info["is_local"]),
            )

            baseline_deviations = (
                self.anomaly_detector.explain_baseline_deviations(merged_flow)
                if anom_score >= self.anomaly_threshold
                else []
            )

            # Avoid expensive SHAP computation on normal traffic unless explicitly requested
            shap_items: List[Dict[str, Any]] = []
            if is_malicious or compute_shap_for_benign:
                shap_items = self.explainer.explain_instance(
                    X[idx], pred_idx, merged_flow, top_k=5, use_shap=True
                )

            evidence = build_human_evidence(
                predicted_category=final_cat,
                detection_status=detection_status,
                confidence=model_prob,
                anomaly_score=anom_score,
                anomaly_status=anomaly_status,
                rule_notes=rule_eval.evidence_notes,
                shap_items=shap_items,
                baseline_deviations=baseline_deviations,
                attack_probability=attack_prob,
                confidence_threshold=self.confidence_threshold,
            )

            results.append(
                DetectionResult(
                    predicted_category=final_cat,
                    model_probability=round(model_prob, 4),
                    confidence=round(model_prob, 4),
                    attack_probability=round(attack_prob, 4),
                    anomaly_score=round(anom_score, 4),
                    anomaly_status=anomaly_status,
                    detection_status=detection_status,
                    risk_level=risk_level,
                    severity=risk_level,
                    hybrid_score=round(hybrid_score, 4),
                    is_malicious=is_malicious,
                    supporting_feature_evidence=evidence,
                    evidence_summary=evidence,
                    detection_timestamp=now_iso,
                    shap_explanation=shap_items,
                    rule_hits=rule_eval.rule_hits,
                    model_version=self.model_version,
                    inference_ms=round(per_flow_ms, 3),
                )
            )
        return results
