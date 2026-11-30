"""Explainable AI module: Global importance, SHAP TreeExplainer, and lightweight fallback."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import shap

from src import get_logger

logger = get_logger(__name__)


class FlowExplainer:
    """Provides global feature importance and per-prediction SHAP/fallback explanations."""

    def __init__(
        self,
        model: Any,
        feature_names: List[str],
        class_names: List[str],
        model_name: str = "random_forest",
    ) -> None:
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names
        self.model_name = model_name
        self._explainer = None
        try:
            self._explainer = shap.TreeExplainer(model)
        except Exception as exc:
            logger.warning(
                "TreeExplainer unavailable for %s (%s); lightweight importance fallback active.",
                model_name,
                exc,
            )

    def get_global_feature_importance(self, top_k: int = 15) -> List[Dict[str, Any]]:
        """Return global feature importances from the trained tree model."""
        importances = getattr(self.model, "feature_importances_", None)
        if importances is None:
            return []
        arr = np.asarray(importances, dtype=float)
        order = np.argsort(arr)[::-1][:top_k]
        return [
            {
                "feature": self.feature_names[i] if i < len(self.feature_names) else f"f_{i}",
                "importance": round(float(arr[i]), 6),
                "model": self.model_name,
            }
            for i in order
        ]

    def explain_instance(
        self,
        x_row: np.ndarray,
        predicted_class_idx: int,
        raw_flow: Dict[str, Any],
        top_k: int = 5,
        use_shap: bool = True,
    ) -> List[Dict[str, Any]]:
        """Return top-k feature contributions via SHAP or lightweight importance fallback."""
        row_2d = np.asarray(x_row, dtype=np.float64).reshape(1, -1)
        contributions: np.ndarray | None = None
        method_used = "lightweight_importance_fallback"

        if use_shap and self._explainer is not None:
            try:
                shap_vals = self._explainer.shap_values(row_2d)
                if isinstance(shap_vals, list):
                    contributions = np.asarray(shap_vals[predicted_class_idx])[0]
                else:
                    arr = np.asarray(shap_vals)
                    if arr.ndim == 3:
                        contributions = arr[0, :, predicted_class_idx]
                    elif arr.ndim == 2:
                        contributions = arr[0]
                if contributions is not None:
                    method_used = f"shap_tree_explainer_{self.model_name}"
            except Exception as exc:
                logger.debug("SHAP evaluation fallback triggered: %s", exc)

        if contributions is None:
            importances = getattr(self.model, "feature_importances_", None)
            if importances is None:
                importances = np.ones(row_2d.shape[1], dtype=float) / max(row_2d.shape[1], 1)
            # Lightweight local proxy using global importance signed by normalized magnitude
            contributions = np.asarray(importances, dtype=float) * np.tanh(row_2d[0] / 100.0)

        abs_order = np.argsort(np.abs(contributions))[::-1][:top_k]
        explanations: List[Dict[str, Any]] = []
        for idx in abs_order:
            fname = (
                self.feature_names[idx]
                if idx < len(self.feature_names)
                else f"feature_{idx}"
            )
            shap_val = float(contributions[idx])
            raw_val = raw_flow.get(fname, float(row_2d[0, idx]))
            explanations.append(
                {
                    "feature": fname,
                    "raw_value": raw_val if isinstance(raw_val, (int, float, str)) else str(raw_val),
                    "shap_value": round(shap_val, 4),
                    "impact": "increases predicted class score" if shap_val >= 0 else "decreases predicted class score",
                    "method": method_used,
                }
            )
        return explanations


def qualify_detection_status(
    detection_status: str,
    model_confidence: float,
    confidence_threshold: float = 0.60,
) -> str:
    """Qualify high-attack-prob detections whose single-class confidence falls below threshold."""
    if detection_status == "Classified Attack" and float(model_confidence) < float(confidence_threshold):
        return "Attack likely — subtype uncertain"
    return detection_status


def build_human_evidence(
    predicted_category: str,
    detection_status: str,
    confidence: float,
    anomaly_score: float,
    anomaly_status: str,
    rule_notes: List[str],
    shap_items: List[Dict[str, Any]],
    baseline_deviations: List[str] | None = None,
    attack_probability: float | None = None,
    confidence_threshold: float = 0.60,
) -> str:
    """Create a plain-English security explanation that treats model output as probabilistic evidence."""
    top_feats = ", ".join(
        f"{item['feature']}={item['raw_value']} ({item['shap_value']:+.3f})"
        for item in shap_items[:3]
    )
    parts: List[str] = []
    atk_note = (
        f"combined attack probability {attack_probability * 100:.1f}%, "
        if attack_probability is not None
        else ""
    )

    if detection_status == "Unclassified Anomaly — Requires Investigation":
        parts.append(
            f"Supervised classifier leaned Benign ({confidence * 100:.1f}% class probability; "
            f"{atk_note}anomaly score {anomaly_score:.2f}), "
            f"while Isolation Forest flagged {anomaly_status.lower()} deviation from the normal Benign profile. "
            "Not forced into an attack category without supporting classification evidence."
        )
    elif detection_status == "Uncertain Prediction":
        parts.append(
            f"Weak indication leaning toward {predicted_category} ({atk_note}"
            f"predicted-class confidence {confidence * 100:.1f}%, anomaly score {anomaly_score:.2f}); "
            "held below alert escalation threshold to limit false positives."
        )
    elif predicted_category == "Benign":
        parts.append(
            f"Traffic aligns with Benign baseline ({confidence * 100:.1f}% Benign probability, "
            f"anomaly score {anomaly_score:.2f}, status: {anomaly_status})."
        )
    elif confidence < confidence_threshold:
        parts.append(
            f"Attack likely — subtype uncertain (top lean: {predicted_category} at "
            f"{confidence * 100:.1f}% class confidence < {confidence_threshold * 100:.0f}% threshold; "
            f"{atk_note}anomaly score {anomaly_score:.2f}). "
            "Do not treat the predicted subtype as confirmed without analyst verification."
        )
    else:
        parts.append(
            f"AI-Classified Attack ({predicted_category}): {atk_note}"
            f"predicted-class confidence {confidence * 100:.1f}% "
            "(probabilistic estimate; requires analyst verification before marking Confirmed)."
        )

    if baseline_deviations:
        parts.append("Observed profile deviations: " + "; ".join(baseline_deviations) + ".")
    elif anomaly_status != "Normal" and detection_status != "Unclassified Anomaly — Requires Investigation":
        parts.append(
            f"Isolation Forest indicates {anomaly_status.lower()} deviation (score {anomaly_score:.2f})."
        )
    if rule_notes:
        parts.append("Deterministic heuristics: " + "; ".join(rule_notes) + ".")
    if top_feats:
        parts.append(f"Top contributing features: {top_feats}.")
    return " ".join(parts)
