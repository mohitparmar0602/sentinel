"""Repository functions for database CRUD and analytical queries."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import delete, desc, func, select
from sqlalchemy.orm import Session

from config.constants import DEVICE_RISK_STATES
from src.database.models import (
    Alert,
    Device,
    Investigation,
    ModelVersion,
    SystemSetting,
    TrafficFlow,
)


def seed_default_settings(session: Session) -> None:
    """Populate initial system settings if missing."""
    defaults = {
        "classifier_confidence_threshold": (
            "0.60",
            "Minimum supervised probability for high-confidence attack evidence",
        ),
        "attack_probability_gate": (
            "0.85",
            "Minimum attack probability (1 - P(Benign)) to escalate supervised alerts",
        ),
        "anomaly_score_threshold": (
            "0.80",
            "Normalised Isolation Forest threshold calibrated on Benign validation traffic",
        ),
        "hybrid_critical_threshold": (
            "0.80",
            "Hybrid score threshold for Critical severity escalation",
        ),
        "active_classifier": (
            "auto",
            "Preferred supervised classifier (auto, random_forest, xgboost)",
        ),
        "email_notifications_enabled": (
            "false",
            "Enable email notification triggers for critical alerts",
        ),
        "notification_recipient": (
            "soc-admin@iotsentinel.local",
            "Target email address for critical security alerts",
        ),
    }
    for key, (value, desc_text) in defaults.items():
        if session.get(SystemSetting, key) is None:
            session.add(
                SystemSetting(
                    key=key, value=value, description=desc_text, updated_by="system"
                )
            )
    session.flush()


def get_setting(session: Session, key: str, default: str = "") -> str:
    """Fetch a setting value by key."""
    row = session.get(SystemSetting, key)
    return row.value if row is not None else default


def set_setting(
    session: Session, key: str, value: str, updated_by: str = "admin", description: str = ""
) -> SystemSetting:
    """Upsert a system setting."""
    row = session.get(SystemSetting, key)
    if row is None:
        row = SystemSetting(
            key=key, value=str(value), description=description, updated_by=updated_by
        )
        session.add(row)
    else:
        row.value = str(value)
        row.updated_by = updated_by
        if description:
            row.description = description
    session.flush()
    return row


def get_all_settings(session: Session) -> List[SystemSetting]:
    """Return all system settings ordered by key."""
    return list(session.scalars(select(SystemSetting).order_by(SystemSetting.key)).all())


def upsert_device(
    session: Session,
    ip_address: str,
    device_name: Optional[str] = None,
    mac_address: Optional[str] = None,
    device_category: str = "IoT Sensor",
    protocol: str = "TCP",
    observed_service: Optional[str] = None,
    location: str = "IoT Segment",
    is_attack: bool = False,
    severity: str = "Info",
) -> Device:
    """Create or update a monitored IoT device entry."""
    device = session.scalar(select(Device).where(Device.ip_address == ip_address))
    now = datetime.now(timezone.utc)
    if device is None:
        services = [observed_service] if observed_service else []
        device = Device(
            device_name=device_name or f"IoT-Device-{ip_address.split('.')[-1]}",
            ip_address=ip_address,
            mac_address=mac_address,
            device_category=device_category,
            protocol=protocol,
            observed_services=json.dumps(services),
            location=location,
            risk_state="Normal",
            first_seen=now,
            last_seen=now,
            total_flows=0,
            alert_count=0,
        )
        session.add(device)
        session.flush()

    device.last_seen = now
    device.total_flows += 1
    if protocol and protocol not in device.protocol:
        device.protocol = f"{device.protocol}, {protocol}"[:32]
    if mac_address and not device.mac_address:
        device.mac_address = mac_address
    if observed_service:
        try:
            current_services = json.loads(device.observed_services or "[]")
        except json.JSONDecodeError:
            current_services = []
        if observed_service not in current_services:
            current_services.append(observed_service)
            device.observed_services = json.dumps(current_services[:20])

    if is_attack and not device.is_quarantined:
        device.alert_count += 1
        if severity in ("Critical", "High"):
            device.risk_state = "High Risk"
        elif device.risk_state == "Normal":
            device.risk_state = "Warning"

    session.flush()
    return device


def list_devices(session: Session) -> List[Device]:
    """Return all monitored devices ordered by alert count and last seen."""
    stmt = select(Device).order_by(desc(Device.alert_count), desc(Device.last_seen))
    return list(session.scalars(stmt).all())


def get_device_by_id(session: Session, device_id: int) -> Optional[Device]:
    """Return a single device by primary key."""
    return session.get(Device, device_id)


def update_device_containment(
    session: Session, device_id: int, quarantine: bool
) -> Optional[Device]:
    """Toggle simulated quarantine status on a device."""
    device = session.get(Device, device_id)
    if device is None:
        return None
    device.is_quarantined = quarantine
    device.risk_state = "Quarantined (Simulated)" if quarantine else (
        "High Risk" if device.alert_count > 0 else "Normal"
    )
    if device.risk_state not in DEVICE_RISK_STATES:
        device.risk_state = "Warning"
    session.flush()
    return device


def record_traffic_flow(
    session: Session,
    device_id: Optional[int],
    source_ip: str,
    destination_ip: str,
    source_port: int,
    destination_port: int,
    protocol: str,
    flow_duration: float,
    packet_count: int,
    packet_rate: float,
    byte_count: int,
    direction: str,
    raw_features: Dict[str, Any],
    source_mode: str,
    predicted_category: str,
    confidence: float,
    anomaly_score: float,
    is_malicious: bool,
    detection_status: str = "Normal Traffic",
    attack_probability: float = 0.0,
) -> TrafficFlow:
    """Persist an analysed traffic flow record."""
    flow = TrafficFlow(
        device_id=device_id,
        source_ip=source_ip,
        destination_ip=destination_ip,
        source_port=int(source_port),
        destination_port=int(destination_port),
        protocol=protocol,
        flow_duration=float(flow_duration),
        packet_count=int(packet_count),
        packet_rate=float(packet_rate),
        byte_count=int(byte_count),
        direction=direction,
        raw_features_json=json.dumps(raw_features, default=str),
        source_mode=source_mode,
        predicted_category=predicted_category,
        detection_status=detection_status,
        confidence=float(confidence),
        attack_probability=float(attack_probability),
        anomaly_score=float(anomaly_score),
        is_malicious=bool(is_malicious),
    )
    session.add(flow)
    session.flush()
    return flow


def create_alert(
    session: Session,
    device_id: Optional[int],
    flow_id: Optional[int],
    source_ip: str,
    destination_ip: str,
    source_port: int,
    destination_port: int,
    protocol: str,
    predicted_category: str,
    model_confidence: float,
    anomaly_score: float,
    hybrid_score: float,
    severity: str,
    evidence_summary: str,
    shap_explanation: List[Dict[str, Any]],
    rule_hits: List[str],
    model_version: str,
    source_mode: str = "simulation",
    raw_label: Optional[str] = None,
    detection_status: str = "Classified Attack",
    attack_probability: float = 0.0,
) -> Alert:
    """Persist a new explainable alert."""
    alert = Alert(
        alert_uid=f"ALT-{uuid.uuid4().hex[:8].upper()}",
        device_id=device_id,
        flow_id=flow_id,
        source_ip=source_ip,
        destination_ip=destination_ip,
        source_port=int(source_port),
        destination_port=int(destination_port),
        protocol=protocol,
        predicted_category=predicted_category,
        detection_status=detection_status,
        raw_label=raw_label,
        model_confidence=float(model_confidence),
        attack_probability=float(attack_probability),
        anomaly_score=float(anomaly_score),
        hybrid_score=float(hybrid_score),
        severity=severity,
        evidence_summary=evidence_summary,
        shap_explanation_json=json.dumps(shap_explanation, default=str),
        rule_hits_json=json.dumps(rule_hits),
        model_version=model_version,
        status="New",
        source_mode=source_mode,
    )
    session.add(alert)
    session.flush()
    return alert


def list_alerts(
    session: Session,
    category: Optional[str] = None,
    severity: Optional[str] = None,
    status: Optional[str] = None,
    device_id: Optional[int] = None,
    detection_status: Optional[str] = None,
    limit: int = 200,
) -> List[Alert]:
    """Query alerts with optional filters."""
    stmt = select(Alert)
    if category and category != "All":
        stmt = stmt.where(Alert.predicted_category == category)
    if severity and severity != "All":
        stmt = stmt.where(Alert.severity == severity)
    if status and status != "All":
        stmt = stmt.where(Alert.status == status)
    if detection_status and detection_status != "All":
        stmt = stmt.where(Alert.detection_status == detection_status)
    if device_id is not None:
        stmt = stmt.where(Alert.device_id == device_id)
    stmt = stmt.order_by(desc(Alert.timestamp), desc(Alert.id)).limit(limit)
    return list(session.scalars(stmt).all())


def get_alert_by_id(session: Session, alert_id: int) -> Optional[Alert]:
    """Return an alert by primary key."""
    return session.get(Alert, alert_id)


def update_alert_investigation(
    session: Session,
    alert_id: int,
    admin_username: str,
    new_status: str,
    note: str = "",
    action_type: str = "Status Update",
    containment_action: Optional[str] = None,
) -> Optional[Alert]:
    """Update alert status and record an investigation timeline entry."""
    alert = session.get(Alert, alert_id)
    if alert is None:
        return None
    prev_status = alert.status
    alert.status = new_status
    alert.updated_at = datetime.now(timezone.utc)
    inv = Investigation(
        alert_id=alert.id,
        admin_username=admin_username,
        action_type=action_type,
        previous_status=prev_status,
        new_status=new_status,
        note=note,
        containment_action=containment_action,
    )
    session.add(inv)
    session.flush()
    return alert


def list_recent_flows(
    session: Session, device_id: Optional[int] = None, limit: int = 200
) -> List[TrafficFlow]:
    """Return recent analysed traffic flows."""
    stmt = select(TrafficFlow)
    if device_id is not None:
        stmt = stmt.where(TrafficFlow.device_id == device_id)
    stmt = stmt.order_by(desc(TrafficFlow.timestamp), desc(TrafficFlow.id)).limit(limit)
    return list(session.scalars(stmt).all())


def register_model_version(
    session: Session,
    model_name: str,
    version: str,
    algorithm: str,
    dataset_name: str,
    train_samples: int,
    test_samples: int,
    metrics: Dict[str, Any],
    artifact_path: str,
    is_active: bool = True,
) -> ModelVersion:
    """Persist a trained model version and its real evaluation metrics."""
    if is_active:
        existing_active = session.scalars(
            select(ModelVersion).where(
                ModelVersion.model_name == model_name,
                ModelVersion.is_active.is_(True),
            )
        ).all()
        for row in existing_active:
            row.is_active = False

    mv = ModelVersion(
        model_name=model_name,
        version=version,
        algorithm=algorithm,
        dataset_name=dataset_name,
        train_samples=int(train_samples),
        test_samples=int(test_samples),
        accuracy=float(metrics.get("accuracy", 0.0)),
        macro_precision=float(metrics.get("macro_precision", 0.0)),
        macro_recall=float(metrics.get("macro_recall", 0.0)),
        macro_f1=float(metrics.get("macro_f1", 0.0)),
        weighted_f1=float(metrics.get("weighted_f1", 0.0)),
        false_positive_rate=float(metrics.get("false_positive_rate", 0.0)),
        training_time_sec=float(metrics.get("training_time_sec", 0.0)),
        avg_inference_ms=float(metrics.get("avg_inference_ms", 0.0)),
        artifact_path=artifact_path,
        metrics_json=json.dumps(metrics, default=str),
        is_active=is_active,
    )
    session.add(mv)
    session.flush()
    return mv


def list_model_versions(session: Session) -> List[ModelVersion]:
    """Return all registered model versions newest first."""
    stmt = select(ModelVersion).order_by(desc(ModelVersion.trained_at), desc(ModelVersion.id))
    return list(session.scalars(stmt).all())


def get_dashboard_summary(session: Session) -> Dict[str, Any]:
    """Aggregate exact KPI counts across full database tables (never capped by UI limits)."""
    total_devices = session.scalar(select(func.count(Device.id))) or 0
    total_flows = session.scalar(select(func.count(TrafficFlow.id))) or 0
    total_alerts = session.scalar(select(func.count(Alert.id))) or 0
    critical_high_alerts = (
        session.scalar(
            select(func.count(Alert.id)).where(
                Alert.severity.in_(["Critical", "High"]),
                Alert.status.notin_(["Resolved", "False Positive"]),
            )
        )
        or 0
    )
    quarantined_devices = (
        session.scalar(
            select(func.count(Device.id)).where(Device.is_quarantined.is_(True))
        )
        or 0
    )

    flow_status_rows = session.execute(
        select(TrafficFlow.detection_status, func.count(TrafficFlow.id)).group_by(
            TrafficFlow.detection_status
        )
    ).all()
    flow_status_counts = {str(k): int(v) for k, v in flow_status_rows if k}
    benign_flows = flow_status_counts.get("Normal Traffic", 0)
    uncertain_flows = flow_status_counts.get("Uncertain Prediction", 0)

    alert_det_rows = session.execute(
        select(Alert.detection_status, func.count(Alert.id)).group_by(Alert.detection_status)
    ).all()
    alert_det_counts = {str(k): int(v) for k, v in alert_det_rows if k}
    classified_alerts = alert_det_counts.get("Classified Attack", 0)
    unclassified_anomalies = alert_det_counts.get(
        "Unclassified Anomaly — Requires Investigation", 0
    )

    inv_status_rows = session.execute(
        select(Alert.status, func.count(Alert.id)).group_by(Alert.status)
    ).all()
    status_counts = {str(k): int(v) for k, v in inv_status_rows if k}

    sev_rows = session.execute(
        select(Alert.severity, func.count(Alert.id)).group_by(Alert.severity)
    ).all()
    severity_counts = {str(k): int(v) for k, v in sev_rows if k}

    cat_rows = session.execute(
        select(Alert.predicted_category, func.count(Alert.id)).group_by(
            Alert.predicted_category
        )
    ).all()
    category_counts = {str(k): int(v) for k, v in cat_rows if k}

    role_rows = session.execute(
        select(Device.device_category, func.count(Device.id)).group_by(
            Device.device_category
        )
    ).all()
    device_role_counts = {str(k): int(v) for k, v in role_rows if k}
    registered_iot_devices = 0
    registered_gateways = 0
    local_endpoints = 0
    public_dns_services = 0
    external_peers = 0
    unknown_endpoints = 0
    for role, cnt in device_role_counts.items():
        if role in {"Registered IoT Device", "Registered IoT Devices"}:
            registered_iot_devices += cnt
        elif role in {"Registered Gateway", "Registered Gateways", "Local Gateways"}:
            registered_gateways += cnt
        elif role in {"Local Endpoint", "Local Endpoints", "Local IoT Devices"}:
            local_endpoints += cnt
        elif role in {"Public DNS", "Public DNS Services"}:
            public_dns_services += cnt
        elif role in {"External Peer", "External Peers", "External Servers"}:
            external_peers += cnt
        elif role in {"Unknown Endpoint", "Unknown Endpoints", "Unknown Network Peers"}:
            unknown_endpoints += cnt
        else:
            registered_iot_devices += cnt

    mode_rows = session.execute(
        select(TrafficFlow.source_mode, func.count(TrafficFlow.id)).group_by(
            TrafficFlow.source_mode
        )
    ).all()
    source_modes = {str(k): int(v) for k, v in mode_rows if k}

    return {
        "total_devices": int(total_devices),
        "registered_iot_devices": int(registered_iot_devices),
        "registered_gateways": int(registered_gateways),
        "local_endpoints": int(local_endpoints),
        "public_dns_services": int(public_dns_services),
        "external_peers": int(external_peers),
        "unknown_endpoints": int(unknown_endpoints),
        "local_iot_devices": int(registered_iot_devices),
        "local_gateways": int(registered_gateways),
        "external_total_peers": int(public_dns_services + external_peers + unknown_endpoints),
        "device_role_counts": device_role_counts,
        "total_flows": int(total_flows),
        "benign_flows": int(benign_flows),
        "total_alerts": int(total_alerts),
        "classified_alerts": int(classified_alerts),
        "unclassified_anomalies": int(unclassified_anomalies),
        "uncertain_flows": int(uncertain_flows),
        "flow_status_counts": flow_status_counts,
        "status_counts": status_counts,
        "severity_counts": severity_counts,
        "category_counts": category_counts,
        "source_modes": source_modes,
        "critical_high_alerts": int(critical_high_alerts),
        "quarantined_devices": int(quarantined_devices),
        "false_positives": int(status_counts.get("False Positive", 0)),
    }


def save_batch_provenance(session: Session, provenance: Dict[str, Any]) -> None:
    """Persist structured provenance metadata for the most recent ingested telemetry batch."""
    set_setting(
        session,
        key="last_batch_provenance_json",
        value=json.dumps(provenance),
        description="Structured metadata for latest ingested flow batch",
        updated_by=str(provenance.get("actor", "system")),
    )


def get_batch_provenance(session: Session) -> Optional[Dict[str, Any]]:
    """Retrieve structured provenance metadata for the latest ingested batch, if available."""
    raw = get_setting(session, "last_batch_provenance_json", "")
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def clear_telemetry_data(session: Session) -> Dict[str, int]:
    """Clear stored telemetry (investigations, alerts, flows, devices) while keeping settings, admins, models, and audit logs."""
    inv_deleted = int(session.execute(delete(Investigation)).rowcount or 0)
    alerts_deleted = int(session.execute(delete(Alert)).rowcount or 0)
    flows_deleted = int(session.execute(delete(TrafficFlow)).rowcount or 0)
    devices_deleted = int(session.execute(delete(Device)).rowcount or 0)
    session.execute(delete(SystemSetting).where(SystemSetting.key == "last_batch_provenance_json"))
    session.flush()
    return {
        "investigations": inv_deleted,
        "alerts": alerts_deleted,
        "flows": flows_deleted,
        "devices": devices_deleted,
    }
