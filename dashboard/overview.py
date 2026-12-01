"""Page 1 — Executive SOC Overview Dashboard."""

from __future__ import annotations

import math

import pandas as pd
import plotly.express as px
import streamlit as st

from config.constants import ATTACK_CATEGORIES, CATEGORY_COLORS
from config.settings import get_settings
from dashboard.components import render_kpi_card, render_page_header
from dashboard.styles import style_plotly_fig
from src.database.connection import get_db_session
from src.database.repository import (
    get_dashboard_summary,
    get_setting,
    list_alerts,
    list_devices,
    list_recent_flows,
)
from src.detection.explainer import qualify_detection_status


def _build_timeline_figure(flows: list) -> px.bar:
    """Aggregate flows into 1m/5m buckets or relative sequential replay windows (never sub-second decimals)."""
    ordered = list(reversed(flows))
    rows = []
    for f in ordered:
        if f.detection_status == "Unclassified Anomaly — Requires Investigation":
            bucket_cls = "Unclassified Anomaly"
        elif f.detection_status == "Uncertain Prediction":
            bucket_cls = "Uncertain Prediction"
        elif f.is_malicious:
            bucket_cls = "Classified Attack"
        else:
            bucket_cls = "Normal Traffic"
        rows.append({"Time": pd.Timestamp(f.timestamp), "Classification": bucket_cls})

    df = pd.DataFrame(rows)
    span_sec = (df["Time"].max() - df["Time"].min()).total_seconds() if len(df) > 1 else 0.0

    if span_sec >= 300.0:
        from src.services.report_service import _resolve_tzinfo

        tz_name = getattr(get_settings(), "app_timezone", "Asia/Kolkata")
        tz_obj, _ = _resolve_tzinfo(tz_name)
        df["TimeLocal"] = df["Time"].dt.tz_localize("UTC").dt.tz_convert(tz_obj) if df["Time"].dt.tz is None else df["Time"].dt.tz_convert(tz_obj)
        freq = "5min" if span_sec >= 3600.0 else "1min"
        df["Bucket"] = df["TimeLocal"].dt.floor(freq).dt.strftime("%H:%M")
        bucket_order = list(dict.fromkeys(df["Bucket"].tolist()))
        tz_abbr = df["TimeLocal"].iloc[0].tzname() or "Local"
        x_title = f"{tz_abbr} Time ({freq} buckets)"
    else:
        n = len(df)
        target_buckets = min(8, max(1, math.ceil(n / 5)))
        step = max(1, math.ceil(n / target_buckets))
        labels = []
        for idx in range(n):
            b_idx = idx // step
            lo = b_idx * step + 1
            hi = min((b_idx + 1) * step, n)
            labels.append(f"Flows {lo}-{hi}" if lo != hi else f"Flow {lo}")
        df["Bucket"] = labels
        bucket_order = list(dict.fromkeys(labels))
        x_title = f"Replay Sequence ({n} flows, {span_sec:.0f}s window)"

    grouped = df.groupby(["Bucket", "Classification"]).size().reset_index(name="Flows")
    totals = df.groupby("Bucket").size().to_dict()
    grouped["Bucket Total"] = grouped["Bucket"].map(totals)

    fig = px.bar(
        grouped,
        x="Bucket",
        y="Flows",
        color="Classification",
        barmode="stack",
        category_orders={"Bucket": bucket_order},
        hover_data={"Bucket Total": True},
        color_discrete_map={
            "Normal Traffic": "#10B981",
            "Uncertain Prediction": "#64748B",
            "Unclassified Anomaly": "#F59E0B",
            "Classified Attack": "#EF4444",
        },
    )
    fig.update_layout(
        xaxis_title=x_title,
        yaxis_title="Flows",
        margin=dict(l=46, r=20, t=46, b=46),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0.0, title_text=""),
    )
    fig.update_yaxes(dtick=max(1, math.ceil(max(totals.values(), default=1) / 5)))
    return style_plotly_fig(fig, height=275)


def _build_all_categories_figure(flows: list, alerts: list) -> tuple[px.bar, list[str]]:
    """Display all 8 canonical categories (plus Unclassified Anomaly) with counts, %, and 0-count clarity."""
    total_flows = max(len(flows), 1)
    benign_count = sum(1 for f in flows if f.predicted_category == "Benign")
    alert_cats = pd.Series([a.predicted_category for a in alerts]).value_counts().to_dict() if alerts else {}

    rows = []
    zero_cats: list[str] = []
    for cat in ATTACK_CATEGORIES:
        cnt = benign_count if cat == "Benign" else int(alert_cats.get(cat, 0))
        pct = (cnt / total_flows) * 100.0
        if cnt == 0:
            zero_cats.append(cat)
        rows.append(
            {
                "Category": cat,
                "Count": cnt,
                "Share": f"{cnt} ({pct:.1f}%)",
                "Fill": CATEGORY_COLORS.get(cat, "#3B82F6") if cnt > 0 else "#CBD5E1",
            }
        )

    unclass_cnt = int(alert_cats.get("Unclassified Anomaly", 0))
    if unclass_cnt > 0:
        rows.append(
            {
                "Category": "Unclassified Anomaly",
                "Count": unclass_cnt,
                "Share": f"{unclass_cnt} ({(unclass_cnt / total_flows) * 100.0:.1f}%)",
                "Fill": CATEGORY_COLORS.get("Unclassified Anomaly", "#64748B"),
            }
        )

    cat_df = pd.DataFrame(rows).iloc[::-1]
    fig = px.bar(
        cat_df,
        x="Count",
        y="Category",
        orientation="h",
        text="Share",
        color="Category",
        color_discrete_map={r["Category"]: r["Fill"] for r in rows},
    )
    max_c = max((r["Count"] for r in rows), default=1)
    fig.update_traces(textposition="outside", cliponaxis=False)
    styled_cat = style_plotly_fig(fig, height=310)
    styled_cat.update_layout(
        showlegend=False,
        xaxis_title="Flows / Alerts",
        yaxis_title="",
        margin=dict(l=12, r=78, t=14, b=40),
        xaxis=dict(range=[0, max(max_c * 1.38, 4)], automargin=True),
        yaxis=dict(automargin=True),
    )
    return styled_cat, zero_cats


def render_overview_page() -> None:
    """Render overview KPIs, timeline, 8-category distribution, recent alerts, and suspicious assets."""
    settings = get_settings()
    mode_label = st.session_state.get("monitoring_mode", "Idle (Simulation Ready)")
    badge_kind = "lime" if "Live" in mode_label else ("cyan" if "Simulation" in mode_label else "blue")

    render_page_header(
        "Security Operations Overview",
        "Real-time hybrid AI intrusion detection telemetry across monitored IoT devices",
        badge_text=f"Status: {mode_label}",
        badge_kind=badge_kind,
    )

    with get_db_session(settings.database_url) as session:
        summary = get_dashboard_summary(session)
        alerts = list_alerts(session, limit=250)
        devices = list_devices(session)
        flows = list_recent_flows(session, limit=300)
        conf_thresh = float(
            get_setting(session, "classifier_confidence_threshold", str(settings.classifier_confidence_threshold))
        )

    local_n = (
        summary.get("local_endpoints", 0)
        + summary.get("registered_iot_devices", 0)
        + summary.get("registered_gateways", 0)
    )
    ext_n = summary.get(
        "external_total_peers",
        summary.get("public_dns_services", 0)
        + summary.get("external_peers", 0)
        + summary.get("unknown_endpoints", 0),
    )
    r1_c1, r1_c2, r1_c3 = st.columns(3)
    with r1_c1:
        render_kpi_card("Local Endpoints / Assets", local_n, "Private LAN (incl. registered)", "cyan")
    with r1_c2:
        render_kpi_card("External Peers", ext_n, "Public DNS / Peers / Unknown", "blue")
    with r1_c3:
        render_kpi_card(
            "Traffic Flows",
            f"{summary['total_flows']:,}",
            f"Normal: {summary.get('benign_flows', 0)} · Uncertain: {summary.get('uncertain_flows', 0)}",
            "green",
        )

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    with r2_c1:
        render_kpi_card(
            "AI-Classified Attacks",
            summary.get("classified_alerts", summary["total_alerts"]),
            f"Unclassified Anomalies: {summary.get('unclassified_anomalies', 0)}",
            "amber",
        )
    with r2_c2:
        render_kpi_card(
            "Critical / High Alerts",
            summary["critical_high_alerts"],
            "Open requiring analyst triage",
            "red" if summary["critical_high_alerts"] > 0 else "green",
        )
    with r2_c3:
        render_kpi_card(
            "Isolated Devices",
            summary["quarantined_devices"],
            "Admin-approved (Simulated)",
            "lime" if summary["quarantined_devices"] > 0 else "green",
        )

    if settings.is_ephemeral_sqlite:
        st.caption(
            "**Storage Notice (Local SQLite):** Local SQLite persistence is intended for local execution and evaluation "
            "and may reset across cloud restarts or 12-hour hibernation. Set an external `DATABASE_URL` (PostgreSQL) "
            "for persistent production alert history."
        )

    if summary["total_flows"] == 0:
        st.info(
            "No traffic flows have been ingested yet. Open **Live Network Monitoring** in the sidebar "
            "to replay a CICIoT2023 test sample batch, upload a flow CSV, or load a starter replay batch below."
        )
        sample_csv = settings.sample_data_dir / "ciciot2023_test_replay_8class_balanced.csv"
        if not sample_csv.exists():
            sample_csv = settings.sample_data_dir / "ciciot2023_test_replay_mixed.csv"
        if sample_csv.exists() and st.button("Load Starter Replay Batch (25 Flows)", type="primary"):
            from dashboard.network_monitor import _get_configured_engine
            from src.monitoring.traffic_replay import load_replay_batch
            from src.services.alert_service import process_flow_batch

            batch_df, total_rows = load_replay_batch(sample_csv, offset=0, batch_size=25)
            engine = _get_configured_engine()
            with get_db_session(settings.database_url) as session:
                process_flow_batch(
                    session,
                    batch_df,
                    engine,
                    source_mode="simulation",
                    batch_metadata={
                        "dataset": "CICIoT2023",
                        "source_file": sample_csv.name,
                        "row_range": f"Rows 1-{len(batch_df)} (of {total_rows})",
                    },
                )
            st.session_state["monitoring_mode"] = "Simulation Mode (CICIoT2023 Replay)"
            st.rerun()
        return

    st.subheader("Traffic Activity Timeline")
    if flows:
        st.plotly_chart(
            _build_timeline_figure(flows),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    st.subheader("8-Class Traffic & Attack Categories")
    fig_cat, zero_cats = _build_all_categories_figure(flows, alerts)
    st.plotly_chart(
        fig_cat,
        use_container_width=True,
        config={"displayModeBar": False},
    )
    if zero_cats:
        st.caption("Zero detections in current window: " + ", ".join(zero_cats))

    col_alerts, col_devices = st.columns([1.45, 1.0])

    with col_alerts:
        st.subheader("Recent Alerts (Probabilistic)")
        if alerts:
            recent_rows = [
                {
                    "Alert ID": a.alert_uid,
                    "Category": a.predicted_category,
                    "Assessment": (
                        "Unclassified Anom."
                        if "Unclassified" in (a.detection_status or "")
                        else (
                            "Subtype Uncertain"
                            if qualify_detection_status(a.detection_status, a.model_confidence, conf_thresh)
                            == "Attack likely — subtype uncertain"
                            else "Classified"
                        )
                    ),
                    "Atk Prob.": f"{float(getattr(a, 'attack_probability', 0.0)):.0%}",
                    "Cls Conf.": f"{a.model_confidence:.0%}",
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
