"""End-to-end Phase 4 tests: CSV upload, packet collector, DB triage, reports, migrations, hashes."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.settings import get_settings
from src.database.connection import get_db_session, init_db
from src.database.repository import (
    get_dashboard_summary,
    list_alerts,
    list_recent_flows,
    seed_default_settings,
    set_setting,
)
from src.detection.hybrid_engine import HybridDetectionEngine
from src.monitoring.flow_extractor import extract_flows_from_packets
from src.monitoring.packet_capture import get_capture_capability_status
from src.monitoring.traffic_replay import normalize_uploaded_csv
from src.security.audit_logger import get_recent_audit_logs
from src.services.alert_service import apply_analyst_decision, process_flow_batch
from src.services.device_service import request_device_containment
from src.services.report_service import export_alerts_csv, export_security_pdf


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_csv_upload_normalization_and_validation() -> None:
    df = pd.DataFrame(
        {
            " Flow Duration ": [1500.0, 2200.0],
            "Flow Packets/s ": [120.0, 95.0],
            "Protocol": [6, 17],
            "Total Fwd Packet": [5, 3],
        }
    )
    normalized, info = normalize_uploaded_csv(df)
    assert info["rows"] == 2
    assert "Flow Duration" in normalized.columns
    assert "Src IP" in normalized.columns and "Protocol" in normalized.columns
    assert "Src IP" in info["filled_defaults"]

    with pytest.raises(ValueError):
        normalize_uploaded_csv(pd.DataFrame())

    with pytest.raises(ValueError):
        normalize_uploaded_csv(pd.DataFrame({"foo": [1, 2], "bar": [3, 4]}))


def test_end_to_end_pipeline_confirmed_vs_unclassified_and_triage(tmp_path: Path, monkeypatch) -> None:
    db_url = f"sqlite:///{(tmp_path / 'phase4_e2e.db').as_posix()}"
    init_db(db_url)

    engine = HybridDetectionEngine(
        confidence_threshold=0.60,
        anomaly_threshold=0.80,
        critical_threshold=0.80,
        attack_probability_gate=0.85,
    )
    sample = pd.read_csv("data/samples/ciciot2023_test_replay_mixed.csv", nrows=4).copy()
    sample["Src IP"] = ["192.168.10.10", "192.168.10.11", "192.168.10.12", "192.168.10.13"]
    # Set flow 1 high packet rate so Benign baseline profile produces concrete anomaly deviation evidence
    sample["Flow Packets/s"] = [5.0, 250_000.0, 80_000.0, 6.0]
    sample["Flow Bytes/s"] = [400.0, 12_000_000.0, 5_000_000.0, 500.0]
    sample["SYN Flag Count"] = [1, 12, 8, 1]
    sample["ACK Flag Count"] = [1, 1, 1, 1]
    sample["Dst Port"] = [443, 443, 80, 443]
    sample["Protocol"] = [6, 6, 6, 6]

    probs_mock = np.array(
        [
            [0.95, 0.01, 0.01, 0.01, 0.01, 0.01, 0.0, 0.0],
            [0.88, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01],
            [0.04, 0.88, 0.03, 0.02, 0.01, 0.01, 0.01, 0.0],
            [0.42, 0.30, 0.08, 0.05, 0.05, 0.04, 0.03, 0.03],
        ],
        dtype=np.float64,
    )
    labels_mock = ["Benign", "Benign", "DoS", "DoS"]
    anom_mock = np.array([0.12, 0.91, 0.86, 0.20], dtype=np.float64)

    monkeypatch.setattr(engine.classifier, "predict_from_matrix", lambda X: (labels_mock, probs_mock))
    monkeypatch.setattr(engine.anomaly_detector, "score_from_matrix", lambda X: anom_mock)

    with get_db_session(db_url) as session:
        seed_default_settings(session)
        set_setting(session, "email_notifications_enabled", "true", updated_by="admin")

        summary = process_flow_batch(session, sample, engine, source_mode="csv_upload")
        assert summary.flows_processed == 4
        assert summary.classified_attacks == 1
        assert summary.unclassified_anomalies == 1
        assert summary.uncertain_predictions == 1
        assert summary.alerts_created == 2  # Classified Attack + Unclassified Anomaly only

        flows = list_recent_flows(session, limit=10)
        assert len(flows) == 4
        statuses = {f.detection_status for f in flows}
        assert statuses == {
            "Normal Traffic",
            "Unclassified Anomaly — Requires Investigation",
            "Classified Attack",
            "Uncertain Prediction",
        }

        unclassified_alerts = list_alerts(
            session, detection_status="Unclassified Anomaly — Requires Investigation"
        )
        assert len(unclassified_alerts) == 1
        assert unclassified_alerts[0].predicted_category == "Unclassified Anomaly"
        assert "Observed profile deviations:" in unclassified_alerts[0].evidence_summary

        classified_alerts = list_alerts(session, detection_status="Classified Attack")
        assert len(classified_alerts) == 1
        assert classified_alerts[0].predicted_category == "DoS"

        dash = get_dashboard_summary(session)
        assert dash["classified_alerts"] == 1
        assert dash["unclassified_anomalies"] == 1
        assert dash["uncertain_flows"] == 1

        # Analyst triage & controlled containment
        target = classified_alerts[0]
        assert apply_analyst_decision(
            session, target.id, "admin", "Confirmed", "Verified volumetric DoS burst."
        )
        assert request_device_containment(
            session, target.device_id, quarantine=True, admin_username="admin", reason="DoS isolation"
        )

        # Reports & Audit Logs
        csv_out = export_alerts_csv(session, filename="test_phase4_alerts.csv")
        pdf_out = export_security_pdf(session, filename="test_phase4_report.pdf")
        assert csv_out.exists() and "Detection Status" in csv_out.read_text(encoding="utf-8")
        assert pdf_out.exists() and pdf_out.stat().st_size > 500
        csv_out.unlink(missing_ok=True)
        pdf_out.unlink(missing_ok=True)

        logs = get_recent_audit_logs(session, limit=20)
        actions = {lg.action for lg in logs}
        assert "ALERT_STATUS_CONFIRMED" in actions
        assert "SIMULATED_QUARANTINE_ENABLED" in actions
        assert "ALERT_NOTIFICATION_DISPATCHED" in actions


def test_live_packet_metadata_flow_extractor_to_hybrid_engine(tmp_path: Path) -> None:
    cap_ok, msg = get_capture_capability_status()
    assert isinstance(cap_ok, bool) and len(msg) > 5

    from scapy.layers.inet import IP, TCP, UDP

    pkts = [
        IP(src="192.168.50.10", dst="10.0.0.5") / TCP(sport=51510, dport=80, flags="S"),
        IP(src="192.168.50.10", dst="10.0.0.5") / TCP(sport=51510, dport=80, flags="PA"),
        IP(src="192.168.50.20", dst="10.0.0.8") / UDP(sport=40001, dport=1883),
    ]
    for i, pkt in enumerate(pkts):
        pkt.time = 1700000000.0 + i * 0.01

    flows_df = extract_flows_from_packets(pkts)
    assert len(flows_df) == 2

    db_url = f"sqlite:///{(tmp_path / 'live_extract.db').as_posix()}"
    init_db(db_url)
    engine = HybridDetectionEngine()
    with get_db_session(db_url) as session:
        seed_default_settings(session)
        summary = process_flow_batch(session, flows_df, engine, source_mode="live_capture:test0")
        assert summary.flows_processed == 2


def test_sqlite_migration_upgrades_legacy_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE traffic_flows (id INTEGER PRIMARY KEY, source_ip VARCHAR(64));"
    )
    conn.execute(
        "CREATE TABLE alerts (id INTEGER PRIMARY KEY, alert_uid VARCHAR(32));"
    )
    conn.commit()
    conn.close()

    init_db(f"sqlite:///{db_path.as_posix()}")
    conn = sqlite3.connect(db_path)
    tf_cols = {r[1] for r in conn.execute("PRAGMA table_info(traffic_flows);").fetchall()}
    al_cols = {r[1] for r in conn.execute("PRAGMA table_info(alerts);").fetchall()}
    conn.close()
    assert "detection_status" in tf_cols
    assert "detection_status" in al_cols


def test_artifact_sha256_integrity_matches_reports() -> None:
    settings = get_settings()
    perf = json.loads((settings.models_dir / "performance_report.json").read_text(encoding="utf-8"))
    hyb = json.loads((settings.models_dir / "hybrid" / "hybrid_config.json").read_text(encoding="utf-8"))
    rf_meta = json.loads((settings.rf_model_dir / "metadata.json").read_text(encoding="utf-8"))
    xgb_meta = json.loads((settings.xgb_model_dir / "metadata.json").read_text(encoding="utf-8"))
    if_meta = json.loads((settings.if_model_dir / "metadata.json").read_text(encoding="utf-8"))

    assert perf["artifact_sha256"]["random_forest"] == rf_meta["artifact_sha256"]
    assert perf["artifact_sha256"]["xgboost"] == xgb_meta["artifact_sha256"]
    assert perf["artifact_sha256"]["isolation_forest"] == if_meta["artifact_sha256"]
    assert perf["artifact_sha256"]["random_forest"] == _sha256(settings.rf_model_dir / "model.joblib")
    assert perf["artifact_sha256"]["xgboost"] == _sha256(settings.xgb_model_dir / "model.json")
    assert perf["artifact_sha256"]["isolation_forest"] == _sha256(settings.if_model_dir / "model.joblib")
    assert perf["model_versions"]["random_forest"] == hyb["model_versions"]["random_forest"]
    assert perf["model_versions"]["xgboost"] == hyb["model_versions"]["xgboost"]
    assert perf["model_versions"]["isolation_forest"] == hyb["model_versions"]["isolation_forest"]


def test_cloud_settings_and_local_collector_pipeline(tmp_path: Path, monkeypatch) -> None:
    from scripts.local_collector import run_local_collector
    from src.monitoring.packet_capture import LiveCaptureResult

    settings = get_settings()
    assert isinstance(settings.is_ephemeral_sqlite, bool)

    sample = pd.read_csv("data/samples/ciciot2023_test_replay_mixed.csv", nrows=5)
    monkeypatch.setattr(
        "scripts.local_collector.capture_live_flows",
        lambda interface, packet_count=60, timeout_sec=8: LiveCaptureResult(
            interface=interface, packets_captured=12, flows_df=sample
        ),
    )

    out_csv = tmp_path / "collector_export.csv"
    rc_csv = run_local_collector(interface="eth0", packet_count=12, export_csv=out_csv)
    assert rc_csv == 0 and out_csv.exists() and len(pd.read_csv(out_csv)) == 5

    db_url = f"sqlite:///{(tmp_path / 'collector.db').as_posix()}"
    rc_db = run_local_collector(interface="eth0", packet_count=12, database_url=db_url)
    assert rc_db == 0
    with get_db_session(db_url) as session:
        dash = get_dashboard_summary(session)
        assert dash["total_flows"] == 5
        logs = get_recent_audit_logs(session, limit=10)
        assert any(lg.action == "REMOTE_COLLECTOR_BATCH_INGESTED" for lg in logs)
