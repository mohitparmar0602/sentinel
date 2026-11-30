"""Alert generation, flow ingestion pipeline, and notification handling."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy.orm import Session

from src import get_logger
from src.data.feature_engineering import infer_direction, normalize_protocol
from src.database.repository import (
    create_alert,
    get_setting,
    record_traffic_flow,
    save_batch_provenance,
    update_alert_investigation,
    upsert_device,
)
from src.detection.hybrid_engine import DetectionResult, HybridDetectionEngine
from src.security.audit_logger import log_audit_event
from src.services.device_service import classify_ip_asset

logger = get_logger(__name__)


@dataclass
class BatchIngestionSummary:
    """Summary of flows processed and alerts generated for a monitoring batch."""

    flows_processed: int
    malicious_detected: int
    benign_detected: int
    alerts_created: int
    critical_alerts: int
    avg_inference_ms: float
    classified_attacks: int = 0
    unclassified_anomalies: int = 0
    uncertain_predictions: int = 0
    batch_id: str = ""


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or (isinstance(value, float) and value != value):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and value != value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def process_flow_batch(
    session: Session,
    df: pd.DataFrame,
    engine: HybridDetectionEngine,
    source_mode: str = "simulation",
    batch_metadata: Optional[Dict[str, Any]] = None,
) -> BatchIngestionSummary:
    """Run hybrid AI detection on a batch of flows and persist devices, flows, and alerts."""
    if df.empty:
        return BatchIngestionSummary(0, 0, 0, 0, 0, 0.0)

    meta = dict(batch_metadata or {})
    batch_id = str(meta.get("batch_id") or uuid.uuid4())
    results: List[DetectionResult] = engine.analyze_batch(df)
    records = df.to_dict(orient="records")

    malicious_count = 0
    alerts_created = 0
    critical_count = 0
    classified_count = 0
    unclassified_count = 0
    uncertain_count = 0

    for row, det in zip(records, results):
        src_ip = str(row.get("Src IP", row.get("source_ip", "192.168.1.100")))
        dst_ip = str(row.get("Dst IP", row.get("destination_ip", "10.0.0.1")))
        src_port = _safe_int(row.get("Src Port", row.get("source_port", 0)))
        dst_port = _safe_int(row.get("Dst Port", row.get("destination_port", 0)))
        proto = normalize_protocol(row.get("Protocol", row.get("protocol", "TCP")))
        duration = _safe_float(row.get("Flow Duration", row.get("flow_duration", 0.0)))
        fwd_pkts = _safe_int(row.get("Total Fwd Packet", row.get("packet_count", 1)))
        bwd_pkts = _safe_int(row.get("Total Bwd packets", 0))
        pkt_count = max(1, fwd_pkts + bwd_pkts)
        pkt_rate = _safe_float(row.get("Flow Packets/s", row.get("packet_rate", 0.0)))
        byte_count = _safe_int(row.get("Total Length of Fwd Packet", 0)) + _safe_int(
            row.get("Total Length of Bwd Packet", 0)
        )
        direction = infer_direction(src_ip, dst_ip)

        asset_info = classify_ip_asset(src_ip, dst_port, asset_metadata=row)
        device = upsert_device(
            session=session,
            ip_address=src_ip,
            device_name=asset_info["device_name"],
            device_category=asset_info["asset_role"],
            protocol=proto,
            observed_service=asset_info["service"],
            location=asset_info["location"],
            is_attack=det.is_malicious,
            severity=det.severity,
        )

        flow_row = record_traffic_flow(
            session=session,
            device_id=device.id,
            source_ip=src_ip,
            destination_ip=dst_ip,
            source_port=src_port,
            destination_port=dst_port,
            protocol=proto,
            flow_duration=duration,
            packet_count=pkt_count,
            packet_rate=pkt_rate,
            byte_count=byte_count,
            direction=direction,
            raw_features={
                "Flow Packets/s": pkt_rate,
                "Flow Bytes/s": _safe_float(row.get("Flow Bytes/s", 0.0)),
                "SYN Flag Count": _safe_int(row.get("SYN Flag Count", 0)),
                "ACK Flag Count": _safe_int(row.get("ACK Flag Count", 0)),
                "Average Packet Size": _safe_float(row.get("Average Packet Size", 0.0)),
            },
            source_mode=source_mode,
            predicted_category=det.predicted_category,
            detection_status=det.detection_status,
            confidence=det.confidence,
            attack_probability=det.attack_probability,
            anomaly_score=det.anomaly_score,
            is_malicious=det.is_malicious,
        )

        if det.detection_status == "Uncertain Prediction":
            uncertain_count += 1

        if det.is_malicious:
            malicious_count += 1
            if det.detection_status == "Unclassified Anomaly — Requires Investigation":
                unclassified_count += 1
            else:
                classified_count += 1
            raw_lbl = row.get("raw_label") or row.get("Attack Name") or row.get("Category")
            create_alert(
                session=session,
                device_id=device.id,
                flow_id=flow_row.id,
                source_ip=src_ip,
                destination_ip=dst_ip,
                source_port=src_port,
                destination_port=dst_port,
                protocol=proto,
                predicted_category=det.predicted_category,
                detection_status=det.detection_status,
                model_confidence=det.confidence,
                attack_probability=det.attack_probability,
                anomaly_score=det.anomaly_score,
                hybrid_score=det.hybrid_score,
                severity=det.severity,
                evidence_summary=det.evidence_summary,
                shap_explanation=det.shap_explanation,
                rule_hits=det.rule_hits,
                model_version=det.model_version,
                source_mode=source_mode,
                raw_label=str(raw_lbl) if raw_lbl is not None else None,
            )
            alerts_created += 1
            if det.severity == "Critical":
                critical_count += 1

    if critical_count > 0 and get_setting(session, "email_notifications_enabled") == "true":
        recipient = get_setting(session, "notification_recipient", "soc-admin@iotsentinel.local")
        logger.info(
            "Smart Alert Notification queued for %s: %d critical alerts in %s mode.",
            recipient,
            critical_count,
            source_mode,
        )
        log_audit_event(
            session=session,
            actor="system",
            action="ALERT_NOTIFICATION_DISPATCHED",
            target_type="notification",
            target_id=recipient,
            details=f"Queued notification for {critical_count} critical alerts in {source_mode} mode.",
        )

    avg_ms = sum(r.inference_ms for r in results) / max(len(results), 1)
    provenance = {
        "dataset": str(meta.get("dataset") or ("CICIoT2023" if source_mode == "simulation" else source_mode)),
        "source_file": str(meta.get("source_file") or ("Simulation Batch" if source_mode == "simulation" else source_mode)),
        "batch_size": int(len(results)),
        "batch_id": batch_id,
        "row_range": str(meta.get("row_range") or f"Rows 1-{len(results)}"),
        "model": str(getattr(engine.classifier, "model_name", "xgboost")),
        "hybrid_version": str(getattr(engine, "model_version", "hybrid-v2")),
        "ingested_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    save_batch_provenance(session, provenance)
    return BatchIngestionSummary(
        flows_processed=len(results),
        malicious_detected=malicious_count,
        benign_detected=len(results) - malicious_count,
        alerts_created=alerts_created,
        critical_alerts=critical_count,
        avg_inference_ms=round(avg_ms, 3),
        classified_attacks=classified_count,
        unclassified_anomalies=unclassified_count,
        uncertain_predictions=uncertain_count,
        batch_id=batch_id,
    )


def apply_analyst_decision(
    session: Session,
    alert_id: int,
    admin_username: str,
    new_status: str,
    note: str,
    containment_action: Optional[str] = None,
) -> bool:
    """Update alert investigation status and append an administrator audit record."""
    alert = update_alert_investigation(
        session=session,
        alert_id=alert_id,
        admin_username=admin_username,
        new_status=new_status,
        note=note,
        action_type="Analyst Review",
        containment_action=containment_action,
    )
    if alert is None:
        return False

    log_audit_event(
        session=session,
        actor=admin_username,
        action=f"ALERT_STATUS_{new_status.upper().replace(' ', '_')}",
        target_type="alert",
        target_id=alert.alert_uid,
        details=f"Set status to {new_status}. Note: {note[:160]}",
    )
    return True
