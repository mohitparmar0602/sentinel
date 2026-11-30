"""Page 7 — Security Reports, Analytics, and CSV/PDF Exports."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config.constants import CATEGORY_COLORS
from config.settings import get_settings
from dashboard.components import render_kpi_card, render_page_header
from dashboard.styles import style_plotly_fig
from src.database.connection import get_db_session
from src.database.repository import get_dashboard_summary, list_alerts, list_devices
from src.security.audit_logger import log_audit_event
from src.services.report_service import build_alerts_dataframe, export_alerts_csv, export_security_pdf


def render_reports_page() -> None:
    """Render threat analytics summaries, false-positive metrics, and CSV/PDF export buttons."""
    settings = get_settings()
    render_page_header(
        "Security Reports & Analytics",
        "Operational incident trends, false-positive tracking, and executive CSV/PDF exports",
    )

    with get_db_session(settings.database_url) as session:
        summary = get_dashboard_summary(session)
        alerts_df = build_alerts_dataframe(session)
        devices = list_devices(session)
        alerts = list_alerts(session, limit=500)

    total_alerts = len(alerts)
    fp_count = sum(1 for a in alerts if a.status == "False Positive")
    confirmed_count = sum(1 for a in alerts if a.status == "Confirmed")
    fp_rate = (fp_count / total_alerts) if total_alerts > 0 else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Total Recorded Alerts", summary["total_alerts"], "All severities", "blue")
    with c2:
        render_kpi_card("AI-Classified Attacks", summary.get("classified_alerts", 0), f"Unclassified Anomalies: {summary.get('unclassified_anomalies', 0)}", "cyan")
    with c3:
        render_kpi_card("Confirmed Incidents", confirmed_count, "Analyst verified", "red")
    with c4:
        render_kpi_card("False Positives", fp_count, f"Analyst FP rate: {fp_rate:.1%}", "amber")
    with c5:
        render_kpi_card("Tracked Endpoints", summary["total_devices"], "In SQLite inventory", "green")

    if alerts_df.empty:
        st.info("No alert records available for analytics or export yet.")
        return

    col_a, col_b = st.columns(2)
    with col_a:
        cat_counts = alerts_df["Top Predicted Category"].value_counts().reset_index()
        cat_counts.columns = ["Top Predicted Category", "Alerts"]
        fig_cat = px.bar(
            cat_counts,
            x="Top Predicted Category",
            y="Alerts",
            color="Top Predicted Category",
            color_discrete_map=CATEGORY_COLORS,
            title="Top Predicted Category Distribution",
        )
        fig_cat.update_layout(showlegend=False)
        st.plotly_chart(style_plotly_fig(fig_cat, height=340), use_container_width=True)

    with col_b:
        dev_rows = [
            {"Endpoint": d.device_name, "Alerts": d.alert_count, "Flows": d.total_flows}
            for d in devices[:10]
            if d.alert_count > 0
        ]
        if dev_rows:
            fig_dev = px.bar(
                pd.DataFrame(dev_rows),
                x="Endpoint",
                y="Alerts",
                color="Alerts",
                color_continuous_scale="Reds",
                title="Most Alerted Endpoints",
            )
            fig_dev.update_coloraxes(colorbar_tickformat=",d", colorbar_nticks=4)
            st.plotly_chart(style_plotly_fig(fig_dev, height=340), use_container_width=True)
        else:
            st.caption("No alerted endpoints to chart yet.")

    alerts_df["Date"] = pd.to_datetime(
        alerts_df["Timestamp (UTC)"].astype(str).str.replace(" UTC", "", regex=False),
        errors="coerce",
    ).dt.date.astype(str)
    daily = alerts_df.groupby(["Date", "Severity"]).size().reset_index(name="Count")
    fig_daily = px.bar(
        daily,
        x="Date",
        y="Count",
        color="Severity",
        title="Daily Alert Volume by Severity",
        color_discrete_map={"Critical": "#EF4444", "High": "#F97316", "Medium": "#F59E0B", "Low": "#3B82F6"},
    )
    st.plotly_chart(style_plotly_fig(fig_daily, height=280), use_container_width=True)

    st.divider()
    st.subheader("Export Security Reports")
    exp_c1, exp_c2 = st.columns(2)

    with exp_c1:
        if st.button("Generate Alerts CSV Export", use_container_width=True):
            with get_db_session(settings.database_url) as session:
                csv_path = export_alerts_csv(session)
                log_audit_event(
                    session,
                    actor=st.session_state.get("admin_username", "admin"),
                    action="EXPORT_CSV_REPORT",
                    target_type="report",
                    target_id=csv_path.name,
                )
            st.download_button(
                "Download CSV File",
                data=csv_path.read_bytes(),
                file_name=csv_path.name,
                mime="text/csv",
                use_container_width=True,
            )

    with exp_c2:
        if st.button("Generate Executive PDF Report", type="primary", use_container_width=True):
            with get_db_session(settings.database_url) as session:
                pdf_path = export_security_pdf(
                    session,
                    monitoring_mode=st.session_state.get("monitoring_mode"),
                )
                log_audit_event(
                    session,
                    actor=st.session_state.get("admin_username", "admin"),
                    action="EXPORT_PDF_REPORT",
                    target_type="report",
                    target_id=pdf_path.name,
                )
            st.download_button(
                "Download PDF File",
                data=pdf_path.read_bytes(),
                file_name=pdf_path.name,
                mime="application/pdf",
                use_container_width=True,
            )
