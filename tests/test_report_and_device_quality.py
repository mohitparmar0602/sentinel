"""Tests for IP asset classification, unique device naming, confidence split, severity, PDF accuracy, and 3 CICIoT2023 replay scenarios."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import get_settings
from src.database.connection import get_db_session, init_db
from src.database.repository import get_dashboard_summary, list_alerts, list_devices, seed_default_settings
from src.detection.hybrid_engine import HybridDetectionEngine
from src.monitoring.traffic_replay import load_replay_batch
from src.services.alert_service import apply_analyst_decision, process_flow_batch
from src.services.device_service import classify_ip_asset
from src.services.report_service import (
    build_alerts_dataframe,
    export_security_pdf,
    verify_model_integrity_status,
)


def test_public_and_private_ip_asset_classification() -> None:
    local_ep = classify_ip_asset("192.168.137.19", port=554)
    local_gw_candidate = classify_ip_asset("192.168.137.1", port=80)
    reg_iot = classify_ip_asset(
        "192.168.137.50",
        port=554,
        asset_metadata={"registered_role": "Registered IoT Device", "registered_device_name": "Lab-Cam-01"},
    )
    reg_gw = classify_ip_asset(
        "192.168.137.1",
        port=80,
        asset_metadata={"registered_role": "Registered Gateway", "registered_device_name": "Core-GW-01"},
    )
    dns = classify_ip_asset("8.8.8.8", port=53)
    ext = classify_ip_asset("47.90.209.117", port=443)
    unknown = classify_ip_asset("not-an-ip", port=31337)

    assert local_ep["asset_role"] == "Local Endpoint" and local_ep["is_local"] is True
    assert local_gw_candidate["asset_role"] == "Local Endpoint" and local_gw_candidate["is_local"] is True
    assert reg_iot["asset_role"] == "Registered IoT Device" and reg_iot["device_name"] == "Lab-Cam-01"
    assert reg_gw["asset_role"] == "Registered Gateway" and reg_gw["device_name"] == "Core-GW-01"
    assert dns["asset_role"] == "Public DNS" and dns["is_local"] is False
    assert ext["asset_role"] == "External Peer" and ext["is_local"] is False
    assert unknown["asset_role"] == "Unknown Endpoint" and unknown["is_local"] is False


def test_unique_device_identities_avoid_last_octet_collision() -> None:
    local_117 = classify_ip_asset("192.168.137.117", port=80)
    pub_117 = classify_ip_asset("47.90.209.117", port=443)
    other_117 = classify_ip_asset("10.0.5.117", port=80)

    names = {local_117["device_name"], pub_117["device_name"], other_117["device_name"]}
    assert len(names) == 3
    assert local_117["asset_role"] == "Local Endpoint"
    assert pub_117["asset_role"] == "External Peer"


def test_combined_attack_prob_vs_class_confidence_and_nuanced_severity(
    tmp_path: Path, monkeypatch
) -> None:
    hyb_cfg = json.loads(Path("models/hybrid/hybrid_config.json").read_text(encoding="utf-8"))
    engine = HybridDetectionEngine()
    assert engine.attack_probability_gate == float(hyb_cfg["attack_probability_gate"]) == 0.85

    sample = pd.read_csv("data/samples/ciciot2023_test_replay_mixed.csv", nrows=2).copy()
    sample["Src IP"] = ["47.90.209.117", "192.168.137.19"]
    sample["Dst Port"] = [443, 554]
    sample["Flow Packets/s"] = [10.0, 25000.0]
    sample["SYN Flag Count"] = [0, 8]
    sample["ACK Flag Count"] = [1, 0]

    # Row 0: external server, dispersed attack probabilities (max class=0.22, combined attack_prob=0.92), low anomaly (0.20)
    # Row 1: local IoT camera, strong DDoS confidence (0.78, combined=0.98), high anomaly (0.95), rule boost
    probs_mock = np.array(
        [
            [0.08, 0.22, 0.18, 0.15, 0.14, 0.10, 0.08, 0.05],
            [0.02, 0.08, 0.78, 0.03, 0.03, 0.02, 0.02, 0.02],
        ],
        dtype=np.float64,
    )
    labels_mock = ["DoS", "DDoS"]
    anom_mock = np.array([0.20, 0.95], dtype=np.float64)

    monkeypatch.setattr(engine.classifier, "predict_from_matrix", lambda X: (labels_mock, probs_mock))
    monkeypatch.setattr(engine.anomaly_detector, "score_from_matrix", lambda X: anom_mock)

    db_url = f"sqlite:///{(tmp_path / 'conf_sev.db').as_posix()}"
    init_db(db_url)
    with get_db_session(db_url) as session:
        seed_default_settings(session)
        process_flow_batch(session, sample, engine, source_mode="simulation")
        alerts = sorted(list_alerts(session, limit=10), key=lambda a: a.id)
        assert len(alerts) == 2

        weak_ext, strong_iot = alerts[0], alerts[1]
        assert round(weak_ext.attack_probability, 2) == 0.92
        assert round(weak_ext.model_confidence, 2) == 0.22
        assert weak_ext.severity in {"Medium", "Low"}  # Not blindly Critical!
        assert strong_iot.severity == "Critical"


def test_pdf_report_zero_alerts_and_unclassified_anomalies(tmp_path: Path, monkeypatch) -> None:
    # Zero alerts case
    db_zero = f"sqlite:///{(tmp_path / 'zero_alerts.db').as_posix()}"
    init_db(db_zero)
    with get_db_session(db_zero) as session:
        seed_default_settings(session)
        pdf_zero = export_security_pdf(
            session,
            filename="test_zero_alerts.pdf",
            monitoring_mode="Dataset Simulation Replay",
            capture_source="ciciot2023_test_replay_benign.csv",
            batch_identifier="Batch-0",
        )
        assert pdf_zero.exists() and pdf_zero.read_bytes().startswith(b"%PDF-")
        pdf_zero.unlink(missing_ok=True)

    # Unclassified anomaly case + lifecycle counts + monitoring mode consistency
    db_anom = f"sqlite:///{(tmp_path / 'unclass_anom.db').as_posix()}"
    init_db(db_anom)
    engine = HybridDetectionEngine()
    sample = pd.read_csv("data/samples/ciciot2023_test_replay_mixed.csv", nrows=2).copy()
    sample["Src IP"] = ["192.168.137.55", "192.168.137.1"]
    sample["Flow Packets/s"] = [150000.0, 5.0]
    sample["SYN Flag Count"] = [1, 1]
    sample["ACK Flag Count"] = [1, 1]
    sample["Dst Port"] = [443, 80]

    probs_mock = np.array(
        [
            [0.88, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01],
            [0.95, 0.01, 0.01, 0.01, 0.01, 0.01, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    labels_mock = ["Benign", "Benign"]
    anom_mock = np.array([0.92, 0.10], dtype=np.float64)

    monkeypatch.setattr(engine.classifier, "predict_from_matrix", lambda X: (labels_mock, probs_mock))
    monkeypatch.setattr(engine.anomaly_detector, "score_from_matrix", lambda X: anom_mock)

    with get_db_session(db_anom) as session:
        seed_default_settings(session)
        process_flow_batch(session, sample, engine, source_mode="csv_upload")
        alerts = list_alerts(session, limit=10)
        assert len(alerts) == 1
        assert apply_analyst_decision(session, alerts[0].id, "admin", "Investigating", "Anomaly review.")

        summary = get_dashboard_summary(session)
        assert summary["total_flows"] == 2
        assert summary["benign_flows"] == 1
        assert summary["unclassified_anomalies"] == 1
        assert summary["local_endpoints"] == 2
        assert summary["registered_iot_devices"] == 0
        assert summary["registered_gateways"] == 0
        assert summary["status_counts"].get("Investigating") == 1

        df_csv = build_alerts_dataframe(session)
        assert "Attack Probability" in df_csv.columns and "Class Confidence" in df_csv.columns

        integrity = verify_model_integrity_status()
        assert integrity["matched"] == integrity["total"] and integrity["total"] == 4

        pdf_anom = export_security_pdf(session, filename="test_unclass_anom.pdf")
        assert pdf_anom.exists() and pdf_anom.stat().st_size > 2000
        pdf_anom.unlink(missing_ok=True)


def test_sqlite_legacy_migration_adds_attack_probability(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy_v2.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE traffic_flows (id INTEGER PRIMARY KEY, detection_status VARCHAR(64));")
    conn.execute("CREATE TABLE alerts (id INTEGER PRIMARY KEY, detection_status VARCHAR(64));")
    conn.commit()
    conn.close()

    init_db(f"sqlite:///{db_file.as_posix()}")
    conn = sqlite3.connect(db_file)
    tf_cols = {r[1] for r in conn.execute("PRAGMA table_info(traffic_flows);").fetchall()}
    al_cols = {r[1] for r in conn.execute("PRAGMA table_info(alerts);").fetchall()}
    conn.close()
    assert "attack_probability" in tf_cols and "attack_probability" in al_cols


def test_three_ciciot2023_replay_demonstrations(tmp_path: Path) -> None:
    engine = HybridDetectionEngine()

    # Scenario 1: Labelled Benign CICIoT2023 sample
    db_1 = f"sqlite:///{(tmp_path / 'scenario1_benign.db').as_posix()}"
    init_db(db_1)
    benign_df, _ = load_replay_batch(Path("data/samples/ciciot2023_test_replay_benign.csv"), offset=0, batch_size=25)
    with get_db_session(db_1) as s1:
        seed_default_settings(s1)
        sum1 = process_flow_batch(s1, benign_df, engine, source_mode="simulation")
        assert sum1.flows_processed == 25
        assert sum1.benign_detected >= 18  # Majority benign with calibrated gating

    # Scenario 2: Mixed CICIoT2023 sample (Benign + multiple attack classes)
    db_2 = f"sqlite:///{(tmp_path / 'scenario2_mixed.db').as_posix()}"
    init_db(db_2)
    mixed_full = pd.read_csv("data/samples/ciciot2023_test_replay_mixed.csv")
    parts = [grp.head(4) for _, grp in mixed_full.groupby("attack_category")]
    mixed_df = pd.concat(parts, ignore_index=True)
    with get_db_session(db_2) as s2:
        seed_default_settings(s2)
        sum2 = process_flow_batch(s2, mixed_df, engine, source_mode="simulation")
        assert sum2.flows_processed == len(mixed_df)
        assert sum2.classified_attacks >= 1
        assert sum2.benign_detected >= 1

    # Scenario 3: Attack-heavy CICIoT2023 sample + analyst triage + PDF report
    db_3 = f"sqlite:///{(tmp_path / 'scenario3_attack.db').as_posix()}"
    init_db(db_3)
    attack_df = mixed_full[mixed_full["attack_category"] != "Benign"].head(30).copy()
    with get_db_session(db_3) as s3:
        seed_default_settings(s3)
        sum3 = process_flow_batch(s3, attack_df, engine, source_mode="simulation")
        assert sum3.flows_processed == 30
        assert sum3.alerts_created >= 5
        alerts3 = list_alerts(s3, limit=30)
        apply_analyst_decision(s3, alerts3[0].id, "admin", "Confirmed", "Verified flood pattern.")
        if len(alerts3) > 1:
            apply_analyst_decision(s3, alerts3[1].id, "admin", "Investigating", "Inspecting SHAP drivers.")
        dash3 = get_dashboard_summary(s3)
        assert dash3["status_counts"].get("Confirmed") == 1
        pdf3 = export_security_pdf(s3, filename="scenario3_attack_report.pdf")
        assert pdf3.exists() and pdf3.stat().st_size > 2000
        pdf3.unlink(missing_ok=True)


def test_subtype_uncertain_qualification_and_8class_sample() -> None:
    from config.constants import ATTACK_CATEGORIES
    from src.detection.explainer import qualify_detection_status

    assert (
        qualify_detection_status("Classified Attack", 0.22, confidence_threshold=0.60)
        == "Attack likely — subtype uncertain"
    )
    assert (
        qualify_detection_status("Classified Attack", 0.78, confidence_threshold=0.60)
        == "Classified Attack"
    )
    assert (
        qualify_detection_status("Unclassified Anomaly — Requires Investigation", 0.90, 0.60)
        == "Unclassified Anomaly — Requires Investigation"
    )

    bal = pd.read_csv("data/samples/ciciot2023_test_replay_8class_balanced.csv")
    assert set(bal.head(25)["attack_category"].unique()) == set(ATTACK_CATEGORIES)


def test_clear_telemetry_data_preserves_settings_and_audit_logs(tmp_path: Path) -> None:
    from src.database.repository import clear_telemetry_data, get_setting
    from src.security.audit_logger import get_recent_audit_logs, log_audit_event

    db_url = f"sqlite:///{(tmp_path / 'clear_telemetry.db').as_posix()}"
    init_db(db_url)
    engine = HybridDetectionEngine(confidence_threshold=0.60, anomaly_threshold=0.80, critical_threshold=0.80, attack_probability_gate=0.85)
    sample = pd.read_csv("data/samples/ciciot2023_test_replay_8class_balanced.csv", nrows=10)

    with get_db_session(db_url) as session:
        seed_default_settings(session)
        process_flow_batch(session, sample, engine, source_mode="simulation")
        log_audit_event(session, actor="admin", action="SIMULATION_BATCH_PROCESSED", target_type="monitoring")
        assert get_dashboard_summary(session)["total_flows"] == 10

        cleared = clear_telemetry_data(session)
        assert cleared["flows"] == 10
        assert get_dashboard_summary(session)["total_flows"] == 0
        assert get_dashboard_summary(session)["total_alerts"] == 0
        assert get_dashboard_summary(session)["total_devices"] == 0
        assert get_setting(session, "attack_probability_gate") == "0.85"
        assert len(get_recent_audit_logs(session, limit=10)) >= 1


def test_8class_balanced_sample_discovery_and_gate_consistency() -> None:
    from config.constants import ATTACK_CATEGORIES
    from src.monitoring.traffic_replay import list_sample_csvs, load_replay_batch, normalize_uploaded_csv

    samples = [p.name for p in list_sample_csvs()]
    assert "ciciot2023_test_replay_8class_balanced.csv" in samples

    path = Path("data/samples/ciciot2023_test_replay_8class_balanced.csv")
    df = pd.read_csv(path)
    assert len(df) == 80
    assert df["target_category"].value_counts().to_dict() == {cat: 10 for cat in ATTACK_CATEGORIES}

    norm_df, info = normalize_uploaded_csv(df)
    assert info["rows"] == 80
    assert info["filled_defaults"] == []

    batch, total = load_replay_batch(path, offset=0, batch_size=80)
    assert total == 80 and len(batch) == 80
    assert float(batch.loc[0, "Flow Packets/s"]) >= 1_000_000.0

    engine = HybridDetectionEngine(
        confidence_threshold=0.60, anomaly_threshold=0.80, critical_threshold=0.80, attack_probability_gate=0.85
    )
    results = engine.analyze_batch(batch)
    assert len(results) == 80
    for r in results:
        if r.detection_status == "Classified Attack":
            assert r.attack_probability >= 0.85 or r.anomaly_score >= 0.80 or bool(r.rule_hits)


def _extract_pdf_text_bytes(pdf_bytes: bytes) -> str:
    import base64
    import re
    import zlib

    chunks: list[str] = []
    for m in re.finditer(rb"stream[\r\n]+(.*?)[\r\n]*endstream", pdf_bytes, re.S):
        raw_stream = m.group(1).strip()
        if raw_stream.endswith(b"~>"):
            body = raw_stream[:-2]
            try:
                chunks.append(zlib.decompress(base64.a85decode(body, adobe=False)).decode("latin1", errors="ignore"))
                continue
            except Exception:
                pass
        try:
            chunks.append(zlib.decompress(raw_stream).decode("latin1", errors="ignore"))
        except Exception:
            chunks.append(raw_stream.decode("latin1", errors="ignore"))
    raw_text = "\n".join(chunks)
    # Collapse ReportLab PDF string operators cleanly so wrapped tokens read continuously
    tokens = re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", raw_text)
    return " ".join(tokens) if tokens else raw_text


def test_timezone_midnight_rollover_and_report_parity(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from src.services.report_service import (
        export_alerts_csv,
        format_report_timestamps,
        validate_report_arithmetic,
    )

    utc_dt = datetime(2026, 11, 30, 23, 38, 32, tzinfo=timezone.utc)
    conv = format_report_timestamps(utc_dt, timezone_name="Asia/Kolkata")
    assert conv["utc_human"] == "30 Nov 2026, 23:38:32 UTC"
    assert conv["local_human"].startswith("01 Dec 2026, 05:08:32 IST")
    assert "UTC+05:30" in conv["local_human"]

    db_url = f"sqlite:///{(tmp_path / 'audit_report.db').as_posix()}"
    init_db(db_url)
    path = Path("data/samples/ciciot2023_test_replay_8class_balanced.csv")
    batch, total = load_replay_batch(path, offset=0, batch_size=80)
    engine = HybridDetectionEngine(
        confidence_threshold=0.60, anomaly_threshold=0.80, critical_threshold=0.80, attack_probability_gate=0.85
    )

    with get_db_session(db_url) as session:
        seed_default_settings(session)
        ingest = process_flow_batch(
            session,
            batch,
            engine,
            source_mode="simulation",
            batch_metadata={
                "dataset": "CICIoT2023",
                "source_file": path.name,
                "row_range": f"Rows 1-{len(batch)} (of {total})",
            },
        )
        summary = get_dashboard_summary(session)
        validate_report_arithmetic(summary)
        assert summary["total_flows"] == 80
        assert (
            summary["registered_iot_devices"]
            + summary["registered_gateways"]
            + summary["local_endpoints"]
            + summary["public_dns_services"]
            + summary["external_peers"]
            + summary["unknown_endpoints"]
        ) == summary["total_devices"]

        csv_path = export_alerts_csv(session, filename="parity_audit.csv", timezone_name="Asia/Kolkata")
        df_csv = pd.read_csv(csv_path)
        for col in (
            "Batch ID",
            "Dataset",
            "Source File",
            "Timestamp (UTC)",
            "Local Timestamp",
            "Timezone",
            "Source IP",
            "Destination IP",
            "Engine Detection Status",
            "Top Predicted Category",
            "Attack Probability",
            "Class Confidence",
            "Anomaly Score",
            "Analyst Assessment",
            "Escalation Trigger",
            "Attack Probability Trigger",
            "Anomaly Threshold Trigger",
            "Deterministic Rule Trigger",
            "Investigation Status",
        ):
            assert col in df_csv.columns
        assert (df_csv["Batch ID"] == ingest.batch_id).all()

        # Alerts escalated under <0.85 gate must report anomaly/rule trigger honestly (not probability trigger)
        sub_gate = df_csv[df_csv["Attack Probability"] < 0.85]
        assert not sub_gate.empty
        assert (sub_gate["Attack Probability Trigger"] == "No (< 0.85)").all()
        assert sub_gate["Escalation Trigger"].str.contains("Anomaly >= 0.80|Rules:").all()

        # Subtype uncertain qualification must appear cleanly without changing Top Predicted Category
        uncertain_rows = df_csv[df_csv["Class Confidence"] < 0.60]
        classified_uncertain = uncertain_rows[uncertain_rows["Engine Detection Status"] == "Classified Attack"]
        assert not classified_uncertain.empty
        assert (classified_uncertain["Analyst Assessment"] == "Attack likely — subtype uncertain").all()

        pdf_path = export_security_pdf(
            session,
            filename="parity_audit.pdf",
            timezone_name="Asia/Kolkata",
            now_utc=utc_dt,
        )
        raw_pdf = pdf_path.read_bytes()
        # Landscape MediaBox exists for Detailed Security Alerts page
        assert b"792" in raw_pdf and b"612" in raw_pdf
        pdf_stream_text = _extract_pdf_text_bytes(raw_pdf)
        assert "01 Dec 2026" in pdf_stream_text
        assert "05:08:32 IST" in pdf_stream_text
        assert "ciciot2023_test_replay_8class_balanced.csv" in pdf_stream_text
        assert ingest.batch_id in pdf_stream_text
        # Full IPs appear without truncation
        assert "192.168.137.81" in pdf_stream_text
        assert "192.168.13..." not in pdf_stream_text

        csv_path.unlink(missing_ok=True)
        pdf_path.unlink(missing_ok=True)
