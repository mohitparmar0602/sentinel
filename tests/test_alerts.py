"""Tests for flow ingestion, alert generation, analyst triage, and CSV/PDF reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.database.connection import get_db_session, init_db
from src.database.repository import get_dashboard_summary, list_alerts, seed_default_settings
from src.detection.hybrid_engine import HybridDetectionEngine
from src.monitoring.traffic_replay import load_replay_batch
from src.services.alert_service import apply_analyst_decision, process_flow_batch
from src.services.report_service import export_alerts_csv, export_security_pdf


def test_replay_detection_alerts_and_reports(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'alerts_test.db').as_posix()}"
    init_db(db_url)
    engine = HybridDetectionEngine()
    expected_dim = getattr(engine.classifier.model, "n_features_in_", None)
    assert expected_dim is None or expected_dim == len(engine.classifier.feature_names)

    batch, total = load_replay_batch(
        Path("data/samples/ciciot2023_test_replay_mixed.csv"), offset=0, batch_size=25
    )
    assert total > 0
    assert len(batch) == 25

    with get_db_session(db_url) as session:
        seed_default_settings(session)
        summary = process_flow_batch(session, batch, engine, source_mode="simulation")
        assert summary.flows_processed == 25
        assert summary.alerts_created >= 1

        alerts = list_alerts(session)
        assert len(alerts) == summary.alerts_created
        first = alerts[0]
        ok = apply_analyst_decision(
            session,
            alert_id=first.id,
            admin_username="admin",
            new_status="Investigating",
            note="Reviewing SHAP drivers in automated test.",
        )
        assert ok

        dash = get_dashboard_summary(session)
        assert dash["total_flows"] == 25
        assert dash["total_devices"] >= 1

        csv_file = export_alerts_csv(session, filename="test_alerts_export.csv")
        pdf_file = export_security_pdf(session, filename="test_report_export.pdf")
        assert csv_file.exists() and csv_file.stat().st_size > 50
        assert pdf_file.exists() and pdf_file.stat().st_size > 500
        # Clean up test exports
        csv_file.unlink(missing_ok=True)
        pdf_file.unlink(missing_ok=True)
