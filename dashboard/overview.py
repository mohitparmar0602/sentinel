"""Page 1 — Executive SOC Overview Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config.constants import CATEGORY_COLORS
from config.settings import get_settings
from dashboard.components import render_kpi_card, render_page_header
from dashboard.styles import style_plotly_fig
from src.database.connection import get_db_session
from src.database.repository import (
    get_dashboard_summary,
    list_alerts,
    list_devices,
    list_recent_flows,
)


def render_overview_page() -> None:
    """Render overview KPIs, attack distribution, timeline, recent alerts, and suspicious devices."""
    settings = get_settings()
    mode_label = st.session_state.get("monitoring_mode", "Idle (Simulation Ready)")
    badge_kind = "green" if "Live" in mode_label else ("cyan" if "Simulation" in mode_label else "blue")

    render_page_header(
        "Security Operations Overview",
        "Real-time hybrid AI intrusion detection telemetry across monitored IoT devices",
        badge_text=f"Status: {mode_label}",
        badge_kind="lime" if badge_kind == "green" else badge_kind,
    )

    with get_db_session(settings.database_url) as session:
        summary = get_dashboard_summary(session)
        alerts = list_alerts(session, limit=250)
        devices = list_devices(session)
        flows = list_recent_flows(session, limit=300)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        local_n = summary.get("local_iot_devices", 0) + summary.get("local_gateways", 0)
        ext_n = summary.get("external_peers", 0)
        render_kpi_card("Local IoT / Gateways", local_n, f"External peers: {ext_n}", "cyan")
    with c2:
        render_kpi_card("Traffic Flows", f"{summary['total_flows']:,}", f"Uncertain: {summary.get('uncertain_flows', 0)}", "blue")
    with c3:
        render_kpi_card(
            "Confirmed Attacks",
            summary.get("classified_alerts", summary["total_alerts"]),
            f"Unclassified Anomalies: {summary.get('unclassified_anomalies', 0)}",
            "amber",
        )
    with c4:
        render_kpi_card(
            "Critical / High",
            summary["critical_high_alerts"],
            "Requires triage",
            "red" if summary["critical_high_alerts"] > 0 else "green",
        )
    with c5:
        render_kpi_card(
            "Isolated",
            summary["quarantined_devices"],
            "Admin-approved",
            "amber" if summary["quarantined_devices"] > 0 else "green",
        )

    if settings.is_ephemeral_sqlite:
        st.caption(
            "**Storage Notice (Demo SQLite):** Local SQLite persistence is intended for local/college demonstrations "
            "and may reset across cloud restarts or 12-hour hibernation. Set an external `DATABASE_URL` (PostgreSQL) "
            "for persistent production alert history."
        )

    if summary["total_flows"] == 0:
        st.info(
            "No traffic flows have been ingested yet. Open **Live Network Monitoring** in the sidebar "
            "to replay a CICIoT2023 test sample batch, upload a flow CSV, or load a starter demo batch below."
        )
        sample_csv = settings.sample_data_dir / "ciciot2023_test_replay_mixed.csv"
        if sample_csv.exists() and st.button("Load Demo Replay Batch (25 Flows)", type="primary"):
            from dashboard.network_monitor import _get_configured_engine
            from src.monitoring.traffic_replay import load_replay_batch
            from src.services.alert_service import process_flow_batch

            batch_df, _ = load_replay_batch(sample_csv, offset=0, batch_size=25)
            engine = _get_configured_engine()
            with get_db_session(settings.database_url) as session:
                process_flow_batch(session, batch_df, engine, source_mode="simulation")
            st.session_state["monitoring_mode"] = "Simulation Mode (CICIoT2023 Demo)"
            st.rerun()
        return

    col_left, col_right = st.columns([1.45, 1.0])

    with col_left:
        st.subheader("Traffic Activity Timeline")
        if flows:
            flow_df = pd.DataFrame(
                [
                    {
                        "Time": f.timestamp,
                        "Classification": (
                            "Unclassified Anomaly"
                            if f.detection_status == "Unclassified Anomaly — Requires Investigation"
                            else ("Classified Attack" if f.is_malicious else "Benign / Uncertain")
                        ),
                        "Packet Rate": f.packet_rate,
                    }
                    for f in reversed(flows)
                ]
            )
            flow_df["Bucket"] = pd.to_datetime(flow_df["Time"]).dt.floor("s")
            grouped = (
                flow_df.groupby(["Bucket", "Classification"])
                .size()
                .reset_index(name="Flows")
            )
            fig_tl = px.area(
                grouped,
                x="Bucket",
                y="Flows",
                color="Classification",
                color_discrete_map={
                    "Benign / Uncertain": "#10B981",
                    "Unclassified Anomaly": "#F59E0B",
                    "Classified Attack": "#EF4444",
                },
            )
            fig_tl.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.20, title_text=""))
            st.plotly_chart(style_plotly_fig(fig_tl, height=320), use_container_width=True)

    with col_right:
        st.subheader("Attack Categories")
        if alerts:
            cat_df = pd.DataFrame(
                [{"Category": a.predicted_category} for a in alerts]
            )
            counts = cat_df["Category"].value_counts().reset_index()
            counts.columns = ["Category", "Count"]
            fig_pie = px.pie(
                counts,
                names="Category",
                values="Count",
                hole=0.58,
                color="Category",
                color_discrete_map=CATEGORY_COLORS,
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent")
            fig_pie.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.12))
            st.plotly_chart(style_plotly_fig(fig_pie, height=320), use_container_width=True)
        else:
            st.success("All analysed flows are currently Benign.")

    col_alerts, col_devices = st.columns([1.4, 1.0])

    with col_alerts:
        st.subheader("Recently Generated Alerts")
        if alerts:
            recent_rows = [
                {
                    "Alert ID": a.alert_uid,
                    "Category": a.predicted_category,
                    "Atk Prob.": f"{float(getattr(a, 'attack_probability', 0.0)):.0%}",
                    "Cls Conf.": f"{a.model_confidence:.0%}",
                    "Anomaly": f"{a.anomaly_score:.2f}",
                    "Severity": a.severity,
                    "Status": a.status,
                }
                for a in alerts[:10]
            ]
            st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No alerts generated yet.")

    with col_devices:
        st.subheader("Most Suspicious Assets")
        suspicious = [d for d in devices if d.alert_count > 0 or d.risk_state != "Normal"]
        if suspicious:
            dev_rows = [
                {
                    "Asset": d.device_name,
                    "IP": d.ip_address,
                    "Alerts": d.alert_count,
                    "Risk": d.risk_state,
                }
                for d in suspicious[:10]
            ]
            st.dataframe(pd.DataFrame(dev_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No suspicious devices flagged.")
