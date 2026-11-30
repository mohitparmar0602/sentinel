"""Tests for database initialization, authentication, audit logs, and device/alert persistence."""

from __future__ import annotations

from pathlib import Path

from config.settings import get_settings
from src.database.connection import get_db_session, init_db
from src.database.repository import (
    create_alert,
    get_dashboard_summary,
    list_alerts,
    list_devices,
    record_traffic_flow,
    seed_default_settings,
    update_alert_investigation,
    update_device_containment,
    upsert_device,
)
from src.security.audit_logger import get_recent_audit_logs, log_audit_event
from src.security.authentication import authenticate_admin, ensure_default_admin


def test_database_and_auth_workflow(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'test_sentinel.db').as_posix()}"
    init_db(db_url)

    with get_db_session(db_url) as session:
        seed_default_settings(session)
        admin = ensure_default_admin(session)
        assert admin.username == "admin"

    with get_db_session(db_url) as session:
        assert authenticate_admin(session, "admin", "wrong-password") is None
        authed = authenticate_admin(session, "admin", get_settings().admin_default_password)
        assert authed is not None

        device = upsert_device(
            session,
            ip_address="192.168.10.25",
            device_name="IoT-Camera-01",
            device_category="IP Camera",
            protocol="TCP",
            observed_service="RTSP",
            is_attack=True,
            severity="Critical",
        )
        flow = record_traffic_flow(
            session=session,
            device_id=device.id,
            source_ip="192.168.10.25",
            destination_ip="10.0.0.5",
            source_port=45122,
            destination_port=554,
            protocol="TCP",
            flow_duration=1.25,
            packet_count=8500,
            packet_rate=6800.0,
            byte_count=510000,
            direction="Outbound",
            raw_features={"Rate": 6800.0},
            source_mode="simulation",
            predicted_category="DDoS",
            confidence=0.94,
            anomaly_score=0.88,
            is_malicious=True,
        )
        alert = create_alert(
            session=session,
            device_id=device.id,
            flow_id=flow.id,
            source_ip="192.168.10.25",
            destination_ip="10.0.0.5",
            source_port=45122,
            destination_port=554,
            protocol="TCP",
            predicted_category="DDoS",
            model_confidence=0.94,
            anomaly_score=0.88,
            hybrid_score=0.91,
            severity="Critical",
            evidence_summary="Elevated packet rate (6800 pps) aligned with DDoS signature.",
            shap_explanation=[{"feature": "Rate", "contribution": 0.42}],
            rule_hits=["HIGH_PACKET_RATE"],
            model_version="rf-v1",
        )
        update_alert_investigation(
            session,
            alert_id=alert.id,
            admin_username="admin",
            new_status="Confirmed",
            note="Verified flood traffic from camera subnet.",
            containment_action="Simulated Quarantine",
        )
        update_device_containment(session, device.id, quarantine=True)
        log_audit_event(
            session,
            actor="admin",
            action="SIMULATED_QUARANTINE",
            target_type="device",
            target_id=str(device.id),
            details="Containment approved by admin.",
        )

    with get_db_session(db_url) as session:
        summary = get_dashboard_summary(session)
        assert summary["total_devices"] == 1
        assert summary["total_flows"] == 1
        assert summary["total_alerts"] == 1
        assert summary["quarantined_devices"] == 1

        devices = list_devices(session)
        assert devices[0].risk_state == "Quarantined (Simulated)"

        alerts = list_alerts(session, category="DDoS")
        assert len(alerts) == 1
        assert alerts[0].status == "Confirmed"
        assert len(alerts[0].investigations) == 1

        logs = get_recent_audit_logs(session)
        assert len(logs) == 1
        assert logs[0].action == "SIMULATED_QUARANTINE"
