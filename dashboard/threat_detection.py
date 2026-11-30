"""Page 4 — Threat Detection Centre with multi-criteria filtering and explainable alerts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.constants import ATTACK_CATEGORIES, INCIDENT_STATUSES, SEVERITY_LEVELS
from config.settings import get_settings
from dashboard.components import render_page_header
from src.database.connection import get_db_session
from src.database.repository import list_alerts, list_devices


def render_threat_detection_page() -> None:
    """Render searchable, filterable AI Threat Detection Centre."""
    settings = get_settings()
    render_page_header(
        "Threat Detection Centre",
        "Hybrid AI predictions combining Random Forest/XGBoost probabilities, Isolation Forest anomaly scores, and traffic rules",
    )

    with get_db_session(settings.database_url) as session:
        devices = list_devices(session)
        device_map = {d.id: f"{d.device_name} ({d.ip_address})" for d in devices}

        f1, f2, f3, f4, f5 = st.columns(5)
        cat_filter = f1.selectbox(
            "Attack Category",
            ["All"] + [c for c in ATTACK_CATEGORIES if c != "Benign"] + ["Unclassified Anomaly"],
        )
        det_filter = f2.selectbox(
            "Detection Type",
            ["All", "Classified Attack", "Unclassified Anomaly — Requires Investigation"],
        )
        sev_filter = f3.selectbox("Severity", ["All"] + SEVERITY_LEVELS)
        stat_filter = f4.selectbox("Investigation Status", ["All"] + INCIDENT_STATUSES)
        dev_choices = ["All"] + list(device_map.values())
        dev_filter_label = f5.selectbox("Affected Device", dev_choices)

        selected_dev_id = None
        if dev_filter_label != "All":
            for d_id, lbl in device_map.items():
                if lbl == dev_filter_label:
                    selected_dev_id = d_id
                    break

        alerts = list_alerts(
            session,
            category=cat_filter,
            severity=sev_filter,
            status=stat_filter,
            device_id=selected_dev_id,
            detection_status=det_filter,
            limit=300,
        )

    if not alerts:
        st.info("No alerts match the selected filters.")
        return

    rows = [
        {
            "Alert ID": a.alert_uid,
            "Timestamp": a.timestamp.strftime("%Y-%m-%d %H:%M:%S") if a.timestamp else "",
            "Device": device_map.get(a.device_id, a.source_ip),
            "Source -> Dest": f"{a.source_ip}:{a.source_port} -> {a.destination_ip}:{a.destination_port}",
            "Protocol": a.protocol,
            "Detection Type": a.detection_status,
            "Attack Category": a.predicted_category,
            "Confidence": f"{a.model_confidence:.1%}",
            "Anomaly Score": round(a.anomaly_score, 3),
            "Hybrid Score": round(a.hybrid_score, 3),
            "Severity": a.severity,
            "Status": a.status,
            "Evidence Summary": a.evidence_summary,
        }
        for a in alerts
    ]

    st.caption(f"Showing {len(rows)} alerts")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.info(
        "To inspect SHAP feature attributions, timeline events, or confirm/quarantine an alert, "
        "select **Alert Investigation** in the sidebar."
    )
