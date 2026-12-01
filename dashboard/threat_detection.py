"""Page 4 — Threat Detection Centre with multi-criteria filtering and expandable alert evidence."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from config.constants import ATTACK_CATEGORIES, INCIDENT_STATUSES, SEVERITY_LEVELS
from config.settings import get_settings
from dashboard.components import render_page_header, severity_badge
from dashboard.styles import style_plotly_fig
from src.database.connection import get_db_session
from src.database.repository import get_setting, list_alerts, list_devices
from src.detection.explainer import qualify_detection_status
from src.services.report_service import format_report_timestamps


def render_threat_detection_page() -> None:
    """Render searchable, filterable AI Threat Detection Centre with expandable SHAP/evidence panel."""
    settings = get_settings()
    render_page_header(
        "Threat Detection Centre",
        "Hybrid AI predictions combining combined attack probability, class confidence, anomaly scores, and traffic rules",
    )

    with get_db_session(settings.database_url) as session:
        devices = list_devices(session)
        device_map = {d.id: f"{d.device_name} ({d.ip_address})" for d in devices}
        conf_thresh = float(
            get_setting(session, "classifier_confidence_threshold", str(settings.classifier_confidence_threshold))
        )
        atk_gate = float(
            get_setting(session, "attack_probability_gate", str(settings.attack_probability_gate))
        )
        anom_thresh = float(
            get_setting(session, "anomaly_score_threshold", str(settings.anomaly_score_threshold))
        )

        f1, f2, f3, f4, f5 = st.columns(5)
        cat_filter = f1.selectbox(
            "Category",
            ["All"] + [c for c in ATTACK_CATEGORIES if c != "Benign"] + ["Unclassified Anomaly"],
        )
        det_filter = f2.selectbox(
            "Type",
            [
                "All",
                "Classified Attack",
                "Attack likely — subtype uncertain",
                "Unclassified Anomaly — Requires Investigation",
            ],
        )
        sev_filter = f3.selectbox("Severity", ["All"] + SEVERITY_LEVELS)
        stat_filter = f4.selectbox("Status", ["All"] + INCIDENT_STATUSES)
        dev_choices = ["All"] + list(device_map.values())
        dev_filter_label = f5.selectbox("Device", dev_choices)

        selected_dev_id = None
        if dev_filter_label != "All":
            for d_id, lbl in device_map.items():
                if lbl == dev_filter_label:
                    selected_dev_id = d_id
                    break

        db_det_filter = (
            "Classified Attack"
            if det_filter == "Attack likely — subtype uncertain"
            else det_filter
        )
        raw_alerts = list_alerts(
            session,
            category=cat_filter,
            severity=sev_filter,
            status=stat_filter,
            device_id=selected_dev_id,
            detection_status=db_det_filter,
            limit=300,
        )

    alerts = [
        a
        for a in raw_alerts
        if det_filter == "All"
        or qualify_detection_status(a.detection_status, a.model_confidence, conf_thresh) == det_filter
        or (det_filter == "Classified Attack" and a.detection_status == "Classified Attack")
    ]

    if not alerts:
        st.info("No alerts match the selected filters.")
        return

    rows = [
        {
            "Alert ID": a.alert_uid,
            "Source IP": a.source_ip,
            "Attack Category": a.predicted_category,
            "Detection Type": qualify_detection_status(a.detection_status, a.model_confidence, conf_thresh),
            "Attack Probability": f"{float(getattr(a, 'attack_probability', 0.0)):.1%}",
            "Class Confidence": f"{a.model_confidence:.1%}",
            "Anomaly Score": round(a.anomaly_score, 3),
            "Severity": a.severity,
            "Investigation Status": a.status,
            "Affected Device": device_map.get(a.device_id, a.source_ip),
        }
        for a in alerts
    ]

    st.caption(
        f"Showing {len(rows)} alerts · Class-confidence qualification threshold: `{conf_thresh:.0%}` "
        "(predictions with high combined attack probability but lower single-class confidence are flagged "
        "*Attack likely — subtype uncertain*)."
    )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Expandable Alert Detail Panel for readable full evidence, probabilities, and SHAP drivers
    with st.expander("Alert Detail Panel — Evidence, Probabilities, Baseline Deviations & SHAP", expanded=True):
        alert_options = {
            f"{a.alert_uid} | {a.predicted_category} ({qualify_detection_status(a.detection_status, a.model_confidence, conf_thresh)}) | {a.source_ip}": a
            for a in alerts
        }
        chosen_lbl = st.selectbox("Select alert for detailed inspection", list(alert_options.keys()))
        sel = alert_options[chosen_lbl]
        qualified = qualify_detection_status(sel.detection_status, sel.model_confidence, conf_thresh)
        atk_prob = float(getattr(sel, "attack_probability", 0.0))
        rule_hits = json.loads(sel.rule_hits_json or "[]")
        if sel.detection_status == "Unclassified Anomaly — Requires Investigation":
            escalation_basis = f"Isolation Forest Anomaly Score ({sel.anomaly_score:.3f} ≥ {anom_thresh:.2f})"
        else:
            triggers = []
            if atk_prob >= atk_gate:
                triggers.append(f"Attack Probability ≥ {atk_gate:.0%}")
            if sel.anomaly_score >= anom_thresh:
                triggers.append(f"Anomaly Score ≥ {anom_thresh:.2f}")
            if rule_hits:
                triggers.append(f"Rules ({', '.join(rule_hits)})")
            escalation_basis = " + ".join(triggers) if triggers else f"Classification gate ({atk_prob:.1%})"

        st.markdown(
            f"""
            <div class="panel-box">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong style="font-size:1.05rem;">{sel.alert_uid} — {sel.predicted_category}</strong>
                    {severity_badge(sel.severity)}
                </div>
                <div style="margin-top:4px;font-size:0.84rem;color:#363E49;"><strong>Assessment:</strong> {qualified}</div>
                <div style="margin-top:2px;font-size:0.82rem;color:#525D6A;"><strong>Escalation Trigger:</strong> {escalation_basis}</div>
                <hr style="border-color:rgba(13,15,18,0.10);margin:8px 0;"/>
                <strong>Affected Device:</strong> {device_map.get(sel.device_id, sel.source_ip)} &nbsp;|&nbsp;
                <strong>Flow Endpoints:</strong> <span class="mono">{sel.source_ip}:{sel.source_port} -> {sel.destination_ip}:{sel.destination_port}</span> ({sel.protocol})<br/>
                <strong>Detection Timestamp ({format_report_timestamps(timezone_name=getattr(settings, 'app_timezone', 'Asia/Kolkata'))['tz_abbr']}):</strong> {format_report_timestamps(sel.timestamp, getattr(settings, 'app_timezone', 'Asia/Kolkata'))['local_iso'] if sel.timestamp else ''} ({format_report_timestamps(sel.timestamp, getattr(settings, 'app_timezone', 'Asia/Kolkata'))['utc_iso'] if sel.timestamp else ''}) &nbsp;|&nbsp;
                <strong>Status:</strong> <strong>{sel.status}</strong><br/>
                <strong>Combined Attack Probability:</strong> {atk_prob:.1%} &nbsp;|&nbsp;
                <strong>Class Confidence:</strong> {sel.model_confidence:.1%} &nbsp;|&nbsp;
                <strong>Anomaly Score:</strong> {sel.anomaly_score:.3f} &nbsp;|&nbsp;
                <strong>Hybrid Score:</strong> {sel.hybrid_score:.3f}<br/>
                <strong>Model Version:</strong> <span class="mono">{sel.model_version}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if qualified == "Attack likely — subtype uncertain":
            st.warning(sel.evidence_summary)
        else:
            st.info(sel.evidence_summary)

        if rule_hits:
            st.markdown("**Triggered Traffic Rules:** " + ", ".join(f"`{r}`" for r in rule_hits))

        shap_items = json.loads(sel.shap_explanation_json or "[]")
        if shap_items:
            shap_df = pd.DataFrame(shap_items)
            shap_df["abs_val"] = shap_df["shap_value"].abs()
            shap_df["Direction"] = shap_df["impact"].map(
                {
                    "increases predicted class score": "Increases score",
                    "decreases predicted class score": "Decreases score",
                    "increases risk": "Increases score",
                    "reduces risk": "Decreases score",
                }
            ).fillna("Contribution")
            shap_df = shap_df.sort_values("abs_val", ascending=True)
            fig_shap = px.bar(
                shap_df,
                x="shap_value",
                y="feature",
                orientation="h",
                color="Direction",
                color_discrete_map={"Increases score": "#EF4444", "Decreases score": "#10B981"},
                hover_data=["raw_value"],
                labels={"shap_value": "SHAP Impact", "feature": ""},
                title="SHAP Feature Drivers",
            )
            styled_shap = style_plotly_fig(fig_shap, height=270)
            styled_shap.update_layout(
                margin=dict(l=12, r=24, t=58, b=46),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, title_text=""),
                yaxis=dict(automargin=True),
            )
            st.plotly_chart(styled_shap, use_container_width=True, config={"displayModeBar": False})
        else:
            st.caption("No SHAP attributions stored for this alert.")
