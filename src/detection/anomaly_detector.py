"""Isolation Forest anomaly detector wrapper with calibrated [0, 1] scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from config.settings import get_settings
from src.data.feature_engineering import engineer_flow_features, load_preprocessing_artifacts


class AnomalyDetector:
    """Computes normalized [0, 1] anomaly scores from a Benign-trained Isolation Forest."""

    def __init__(
        self,
        preprocessing_path: Path | None = None,
        model_path: Path | None = None,
    ) -> None:
        settings = get_settings()
        prep_file = preprocessing_path or (
            settings.preprocessing_dir / "preprocessing_pipeline.joblib"
        )
        prep_payload = load_preprocessing_artifacts(prep_file)
        self.preprocessor = prep_payload["preprocessor"]

        if_file = model_path or (settings.if_model_dir / "model.joblib")
        if not if_file.exists():
            if_file = settings.if_model_dir / "if_model.joblib"
        payload = joblib.load(if_file)
        self.model = payload["model"]
        self.low_ref = float(payload["low_ref"])
        self.high_ref = float(payload["high_ref"])
        self.calibrated_threshold = float(payload.get("calibrated_threshold", 0.80))
        self.benign_baseline_profile: Dict[str, Dict[str, float]] = dict(
            payload.get("benign_baseline_profile") or {}
        )
        if not self.benign_baseline_profile:
            prof_file = settings.if_model_dir / "baseline_profile.json"
            if prof_file.exists():
                try:
                    self.benign_baseline_profile = json.loads(prof_file.read_text(encoding="utf-8"))
                except Exception:
                    self.benign_baseline_profile = {}

        meta_file = settings.if_model_dir / "metadata.json"
        self.metadata: Dict[str, Any] = (
            json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        )

    def explain_baseline_deviations(self, flow: Dict[str, Any], max_notes: int = 3) -> List[str]:
        """Compare flow statistics against the Benign training profile for human-readable anomaly evidence."""
        prof = self.benign_baseline_profile
        if not prof:
            return []

        def _val(key: str) -> float | None:
            raw = flow.get(key)
            if raw is None:
                return None
            try:
                v = float(raw)
                return v if np.isfinite(v) else None
            except (TypeError, ValueError):
                return None

        findings: List[tuple[float, str]] = []

        pkt_rate = _val("Flow Packets/s")
        if pkt_rate is not None and "Flow Packets/s" in prof:
            p95 = max(prof["Flow Packets/s"].get("p95", 0.0), 1.0)
            if pkt_rate > p95:
                findings.append((pkt_rate / p95, f"Unusually high packet rate ({pkt_rate:,.1f}/s vs Benign p95 {p95:,.1f}/s)"))

        byte_rate = _val("Flow Bytes/s")
        if byte_rate is not None and "Flow Bytes/s" in prof:
            p95 = max(prof["Flow Bytes/s"].get("p95", 0.0), 1.0)
            if byte_rate > p95:
                findings.append((byte_rate / p95, f"Elevated byte throughput ({byte_rate:,.0f} B/s vs Benign p95 {p95:,.0f} B/s)"))

        dur = _val("Flow Duration")
        if dur is not None and "Flow Duration" in prof:
            med = max(prof["Flow Duration"].get("median", 0.0), 1.0)
            p95 = max(prof["Flow Duration"].get("p95", 0.0), 1.0)
            if dur > p95:
                findings.append((dur / p95, f"Unexpectedly long flow duration ({dur / 1000.0:.1f} ms vs Benign p95 {p95 / 1000.0:.1f} ms)"))
            elif med >= 1000.0 and dur < 0.05 * med:
                findings.append((med / max(dur, 1.0), f"Unexpectedly short burst duration ({dur / 1000.0:.2f} ms vs Benign median {med / 1000.0:.1f} ms)"))

        fwd = _val("Total Fwd Packet")
        bwd = _val("Total Bwd packets")
        if fwd is not None and "Total Fwd Packet" in prof:
            p95_f = max(prof["Total Fwd Packet"].get("p95", 0.0), 1.0)
            if fwd > p95_f:
                findings.append((fwd / p95_f, f"Unusual forward packet count ({int(fwd)} pkts vs Benign p95 {int(p95_f)})"))
        if bwd is not None and "Total Bwd packets" in prof:
            p95_b = max(prof["Total Bwd packets"].get("p95", 0.0), 1.0)
            if bwd > p95_b:
                findings.append((bwd / p95_b, f"Unusual backward packet count ({int(bwd)} pkts vs Benign p95 {int(p95_b)})"))

        syn = _val("SYN Flag Count") or 0.0
        rst = _val("RST Flag Count") or 0.0
        if "SYN Flag Count" in prof and syn > max(prof["SYN Flag Count"].get("p95", 0.0), 1.0):
            p95_s = prof["SYN Flag Count"]["p95"]
            findings.append((syn / max(p95_s, 1.0), f"Deviation from normal TCP SYN profile ({int(syn)} flags vs Benign p95 {p95_s:.1f})"))
        if "RST Flag Count" in prof and rst > max(prof["RST Flag Count"].get("p95", 0.0), 1.0):
            p95_r = prof["RST Flag Count"]["p95"]
            findings.append((rst / max(p95_r, 1.0), f"Deviation from normal TCP RST profile ({int(rst)} flags vs Benign p95 {p95_r:.1f})"))

        findings.sort(key=lambda item: item[0], reverse=True)
        return [msg for _, msg in findings[:max_notes]]

    def score_from_matrix(self, X: np.ndarray) -> np.ndarray:
        """Compute normalized [0.0, 1.0] anomaly scores from preprocessed feature matrix."""
        raw = -self.model.decision_function(X)
        norm = (raw - self.low_ref) / max(self.high_ref - self.low_ref, 1e-9)
        return np.clip(norm, 0.0, 1.0)

    def score(self, df: pd.DataFrame, threshold: float | None = None) -> List[Dict[str, float | bool]]:
        """Score a DataFrame of raw traffic flows against the Benign baseline."""
        thresh = self.calibrated_threshold if threshold is None else float(threshold)
        engineered = engineer_flow_features(df)
        X = self.preprocessor.transform(engineered)
        scores = self.score_from_matrix(X)
        return [
            {
                "anomaly_score": float(s),
                "is_anomalous": bool(s >= thresh),
            }
            for s in scores
        ]
