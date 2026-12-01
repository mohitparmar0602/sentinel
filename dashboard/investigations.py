"""Page 6 — Alert Investigation, SHAP Explainability, Timeline, and Controlled Response."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from config.constants import INCIDENT_STATUSES
from config.settings import get_settings
from dashboard.components import render_page_header, severity_badge
from dashboard.styles import style_plotly_fig
from src.database.connection import get_db_session
from src.database.repository import get_alert_by_id, get_setting, list_alerts
from src.detection.explainer import qualify_detection_status
from src.services.alert_service import apply_analyst_decision
from src.services.device_service import request_device_containment
from src.services.report_service import format_report_timestamps


def render_investigations_page() -> None:
    """Render detailed alert evidence, SHAP drivers, incident timeline, and admin response controls."""
    settings = get_settings()
    render_page_header(
        "Alert Investigation & Incident Response",
        "Inspect SHAP feature attributions, record analyst decisions, and authorise controlled containment",
    )

    with get_db_session(settings.database_url) as session:
        alerts = list_alerts(session, limit=200)

    if not alerts:
        st.info("No alerts available to investigate yet. Process a traffic batch in Live Network Monitoring.")
        return

    options = {
        f"{a.alert_uid} | {a.predicted_category} [{a.detection_status}] ({a.severity}) | {a.source_ip} | [{a.status}]": a.id
        for a in alerts
    }
    selected_label = st.selectbox("Select Alert to Investigate", list(options.keys()))
    alert_id = options[selected_label]

    with get_db_session(settings.database_url) as session:
        alert = get_alert_by_id(session, alert_id)
        if alert is None:
            st.error("Alert not found.")
            return
        device = alert.device
        investigations = list(alert.investigations)
        conf_thresh = float(
            get_setting(session, "classifier_confidence_threshold", str(settings.classifier_confidence_threshold))
        )

    col_info, col_xai = st.columns([1.15, 1.0])

    with col_info:
        qualified_status = qualify_detection_status(alert.detection_status, alert.model_confidence, conf_thresh)
        is_unclassified = "Unclassified" in (alert.detection_status or "")
        is_subtype_uncertain = qualified_status == "Attack likely — subtype uncertain"
        badge_note = (
            "UNCLASSIFIED ANOMALY"
            if is_unclassified
            else ("ATTACK LIKELY — SUBTYPE UNCERTAIN" if is_subtype_uncertain else "AI-CLASSIFIED ATTACK")
        )
        st.markdown(
            f"""
            <div class="panel-box">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong style="font-size:1.1rem;">{alert.alert_uid} — {alert.predicted_category}</strong>
                    {severity_badge(alert.severity)}
                </div>
                <div style="margin-top:4px;font-size:0.82rem;color:#5E6875;"><strong>{badge_note}:</strong> {qualified_status}</div>
                <hr style="border-color:rgba(13,15,18,0.10);margin:10px 0;"/>
                <strong>Affected Device:</strong> {device.device_name if device else alert.source_ip}
                (<span class="mono">{alert.source_ip}:{alert.source_port}</span>)<br/>
                <strong>Destination:</strong> <span class="mono">{alert.destination_ip}:{alert.destination_port}</span> ({alert.protocol})<br/>
                <strong>Timestamp ({format_report_timestamps(timezone_name=getattr(settings, 'app_timezone', 'Asia/Kolkata'))['tz_abbr']}):</strong> {format_report_timestamps(alert.timestamp, getattr(settings, 'app_timezone', 'Asia/Kolkata'))['local_iso'] if alert.timestamp else ''} ({format_report_timestamps(alert.timestamp, getattr(settings, 'app_timezone', 'Asia/Kolkata'))['utc_iso'] if alert.timestamp else ''})<br/>
                <strong>Combined Attack Probability:</strong> {float(getattr(alert, 'attack_probability', 0.0)):.1%} &nbsp;|&nbsp;
                <strong>Predicted-Class Confidence:</strong> {alert.model_confidence:.1%}<br/>
                <strong>Anomaly Score:</strong> {alert.anomaly_score:.3f} &nbsp;|&nbsp;
                <strong>Hybrid Score:</strong> {alert.hybrid_score:.3f}<br/>
                <strong>Model Version:</strong> <span class="mono">{alert.model_version}</span> &nbsp;|&nbsp;
                <strong>Current Status:</strong> <strong>{alert.status}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**Supporting Evidence & Baseline Profile Deviations**")
        if is_unclassified:
            st.warning(alert.evidence_summary)
        else:
            st.info(alert.evidence_summary)

        rule_hits = json.loads(alert.rule_hits_json or "[]")
        if rule_hits:
            st.markdown("**Triggered Traffic Rules:** " + ", ".join(f"`{r}`" for r in rule_hits))

    with col_xai:
        st.markdown("**Explainable AI (SHAP Feature Attribution)**")
        shap_items = json.loads(alert.shap_explanation_json or "[]")
        if shap_items:
            shap_df = pd.DataFrame(shap_items)
            shap_df["abs_val"] = shap_df["shap_value"].abs()
            shap_df = shap_df.sort_values("abs_val", ascending=True)
            fig_shap = px.bar(
                shap_df,
                x="shap_value",
                y="feature",
                orientation="h",
                color="impact",
                color_discrete_map={
                    "increases predicted class score": "#EF4444",
                    "decreases predicted class score": "#10B981",
                    "increases risk": "#EF4444",
                    "reduces risk": "#10B981",
                },
                hover_data=["raw_value"],
                labels={"shap_value": "SHAP Impact", "feature": ""},
                title="SHAP Feature Contributions",
            )
            st.plotly_chart(style_plotly_fig(fig_shap, height=320), use_container_width=True)
        else:
            st.caption("No SHAP attributions stored for this alert.")

    st.divider()
    col_action, col_timeline = st.columns([1.0, 1.1])

    with col_action:
        st.subheader("Analyst Triage & Controlled Response")
        admin_user = st.session_state.get("admin_username", "admin")
        new_status = st.selectbox(
            "Update Investigation Status",
            INCIDENT_STATUSES,
            index=INCIDENT_STATUSES.index(alert.status) if alert.status in INCIDENT_STATUSES else 0,
        )
        note = st.text_area(
            "Investigation Note",
            placeholder="Document packet inspection findings, false-positive rationale, or escalation details...",
        )
        approve_quarantine = False
        if device is not None:
            approve_quarantine = st.checkbox(
                f"Quarantine {device.ip_address} (Sim)",
                value=device.is_quarantined,
                help="Device isolation never happens automatically; explicit administrator approval is logged.",
            )

        if st.button("Save Investigation Decision", type="primary", use_container_width=True):
            containment_note = None
            with get_db_session(settings.database_url) as session:
                if device is not None and approve_quarantine != device.is_quarantined:
                    containment_note = (
                        "Simulated Quarantine Approved" if approve_quarantine else "Simulated Quarantine Released"
                    )
                    request_device_containment(
                        session=session,
                        device_id=device.id,
                        quarantine=approve_quarantine,
                        admin_username=admin_user,
                        reason=note or f"Action via alert {alert.alert_uid}",
                    )
                apply_analyst_decision(
                    session=session,
                    alert_id=alert.id,
                    admin_username=admin_user,
                    new_status=new_status,
                    note=note or f"Status updated to {new_status}",
                    containment_action=containment_note,
                )
            st.success(f"Updated {alert.alert_uid} to {new_status} and recorded audit log.")
            st.rerun()

    with col_timeline:
        st.subheader("Incident Investigation Timeline")
        if investigations:
            tz_name = getattr(settings, "app_timezone", "Asia/Kolkata")
            tz_abbr = format_report_timestamps(timezone_name=tz_name)["tz_abbr"]
            tl_rows = [
                {
                    f"Time ({tz_abbr})": format_report_timestamps(inv.created_at, tz_name)["local_iso"] if inv.created_at else "",
                    "Admin": inv.admin_username,
                    "Transition": f"{inv.previous_status} -> {inv.new_status}",
                    "Containment": inv.containment_action or "—",
                    "Note": inv.note,
                }
                for inv in investigations
            ]
            st.dataframe(pd.DataFrame(tl_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("Alert is awaiting initial administrator triage.")
