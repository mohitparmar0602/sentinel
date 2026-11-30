"""Page 2 — Live Network Monitoring & Dataset Simulation Mode."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import get_settings
from dashboard.components import render_kpi_card, render_page_header
from dashboard.styles import style_plotly_fig
from src.database.connection import get_db_session
from src.database.repository import (
    clear_telemetry_data,
    get_dashboard_summary,
    get_setting,
    list_recent_flows,
)
from src.detection.hybrid_engine import HybridDetectionEngine
from src.monitoring.packet_capture import (
    capture_live_flows,
    get_capture_capability_status,
    list_network_interfaces,
)
from src.monitoring.traffic_replay import (
    list_sample_csvs,
    load_replay_batch,
    normalize_uploaded_csv,
)
from src.security.audit_logger import log_audit_event
from src.services.alert_service import process_flow_batch


@st.cache_resource
def _load_engine(
    classifier_pref: str,
    conf_th: float,
    anom_th: float,
    crit_th: float,
    atk_gate: float,
) -> HybridDetectionEngine:
    pref = None if classifier_pref == "auto" else classifier_pref
    return HybridDetectionEngine(
        classifier_name=pref,
        confidence_threshold=conf_th,
        anomaly_threshold=anom_th,
        critical_threshold=crit_th,
        attack_probability_gate=atk_gate,
    )


def _get_configured_engine() -> HybridDetectionEngine:
    settings = get_settings()
    with get_db_session(settings.database_url) as session:
        pref = get_setting(session, "active_classifier", "auto")
        conf_th = float(get_setting(session, "classifier_confidence_threshold", "0.60"))
        anom_th = float(get_setting(session, "anomaly_score_threshold", "0.80"))
        crit_th = float(get_setting(session, "hybrid_critical_threshold", "0.80"))
        atk_gate = float(get_setting(session, "attack_probability_gate", "0.85"))
    return _load_engine(pref, conf_th, anom_th, crit_th, atk_gate)


def render_network_monitor_page() -> None:
    """Render Simulation Mode (CICIoT2023 CSV replay) and Authorised Live Capture Mode."""
    settings = get_settings()
    render_page_header(
        "Live Network Monitoring",
        "Explicitly separated Dataset Simulation Mode and Authorised Local Interface Capture",
        badge_text=st.session_state.get("monitoring_mode", "Ready"),
        badge_kind="blue",
    )

    tab_sim, tab_live = st.tabs(
        ["Dataset Simulation Mode (CICIoT2023 Replay)", "Authorised Live Interface Capture"]
    )

    with tab_sim:
        st.warning(
            "**Simulation Mode Notice:** Flows analysed here are replayed from stored CSV captures "
            "(untouched CICIoT2023 test split or uploaded sample CSVs) for reproducible demonstration — "
            "not live local network traffic."
        )
        samples = list_sample_csvs()
        col_src, col_batch = st.columns([2, 1])
        with col_src:
            uploaded = st.file_uploader(
                "Optional: Upload an authorised CICFlowMeter/CICIoT2023 CSV", type=["csv"]
            )
            selected_sample: Path | None = None
            if samples:
                sample_names = [p.name for p in samples]
                chosen = st.selectbox("Select stored test replay CSV", sample_names)
                selected_sample = settings.sample_data_dir / chosen
        with col_batch:
            batch_size = st.slider("Batch size (flows)", min_value=5, max_value=100, value=25, step=5)
            offset = st.session_state.get("replay_offset", 0)
            st.caption(f"Current replay cursor: row {offset}")
            replace_telemetry = st.checkbox(
                "Replace existing stored telemetry",
                value=False,
                help="Clears previously saved demo flows, alerts, and devices before analysing this batch so Overview and Reports reflect only this run.",
            )

        btn_col1, btn_col2, btn_col3 = st.columns(3)
        run_batch = btn_col1.button("Process Replay Batch", type="primary", use_container_width=True)
        reset_cursor = btn_col2.button("Reset Cursor", use_container_width=True)
        stop_sim = btn_col3.button("Set Status: Idle", use_container_width=True)

        if reset_cursor:
            st.session_state["replay_offset"] = 0
            st.toast("Replay cursor reset to row 0.")
        if stop_sim:
            st.session_state["monitoring_mode"] = "Idle"
            st.rerun()

        if run_batch:
            try:
                engine = _get_configured_engine()
            except FileNotFoundError:
                st.error(
                    "Trained model artifacts were not found in `models/`. "
                    "Run `python -m src.training.evaluate` first."
                )
                return

            if uploaded is not None:
                try:
                    raw_up = pd.read_csv(uploaded, low_memory=False)
                    df_up, up_info = normalize_uploaded_csv(raw_up)
                except Exception as exc:
                    st.error(f"Invalid uploaded traffic CSV: {exc}")
                    return
                total_rows = up_info["rows"]
                batch_df = df_up.iloc[offset % total_rows : min((offset % total_rows) + batch_size, total_rows)].copy()
                mode_source = "csv_upload"
            elif selected_sample is not None:
                batch_df, total_rows = load_replay_batch(selected_sample, offset=offset, batch_size=batch_size)
                mode_source = "simulation"
            else:
                st.error("No sample CSV available in `data/samples/`.")
                return

            if not batch_df.empty:
                actor = st.session_state.get("admin_username", "admin")
                with get_db_session(settings.database_url) as session:
                    if replace_telemetry:
                        cleared = clear_telemetry_data(session)
                        log_audit_event(
                            session,
                            actor=actor,
                            action="TELEMETRY_CLEARED_FOR_REPLAY",
                            target_type="telemetry",
                            details=(
                                f"Cleared prior telemetry before batch replay "
                                f"(flows={cleared['flows']}, alerts={cleared['alerts']}, devices={cleared['devices']})."
                            ),
                        )
                    summary = process_flow_batch(
                        session=session,
                        df=batch_df,
                        engine=engine,
                        source_mode=mode_source,
                    )
                    log_audit_event(
                        session,
                        actor=actor,
                        action="CSV_UPLOAD_ANALYSED" if mode_source == "csv_upload" else "SIMULATION_BATCH_PROCESSED",
                        target_type="monitoring",
                        details=(
                            f"Processed {summary.flows_processed} flows ({mode_source}); "
                            f"classified={summary.classified_attacks}, unclassified_anomalies={summary.unclassified_anomalies}, "
                            f"uncertain={summary.uncertain_predictions}, alerts={summary.alerts_created}"
                        ),
                    )
                st.session_state["replay_offset"] = (offset + batch_size) % max(total_rows, 1)
                st.session_state["monitoring_mode"] = (
                    "CSV Upload Analysis" if mode_source == "csv_upload" else "Simulation Mode (CICIoT2023 Replay)"
                )
                normal_only = max(summary.benign_detected - summary.uncertain_predictions, 0)
                st.success(
                    f"Analysed {summary.flows_processed} flows in {summary.avg_inference_ms:.2f} ms/flow — "
                    f"Classified Attacks: {summary.classified_attacks}, "
                    f"Unclassified Anomalies: {summary.unclassified_anomalies}, "
                    f"Uncertain: {summary.uncertain_predictions}, Normal Benign: {normal_only}."
                )

    with tab_live:
        cap_ok, cap_msg = get_capture_capability_status()
        if settings.is_cloud_hosted:
            st.warning(
                "**Cloud Hosting Live Capture Notice:** A remote cloud container cannot sniff your personal "
                "laptop's local network interface. Use **Dataset Simulation / CSV Upload Mode** in the cloud demo, "
                "or run `python scripts/local_collector.py --interface <NIC>` locally on an authorised network to push "
                "header-only telemetry into a shared external `DATABASE_URL` or export a sanitized CSV."
            )
        st.info(
            "**Authorised Live Capture:** Collects packet header metadata (IPs, ports, protocol, packet/byte counts, "
            f"TCP flags, inter-arrival timing) from an explicitly selected interface. Packet payloads are never stored.\n\n{cap_msg}"
        )
        interfaces = list_network_interfaces()
        c_if, c_cnt, c_to = st.columns([2, 1, 1])
        chosen_iface = c_if.selectbox("Permitted Local Interface", interfaces)
        pkt_count = c_cnt.number_input("Packet limit", min_value=10, max_value=300, value=40, step=10)
        timeout_sec = c_to.number_input("Capture timeout (s)", min_value=2, max_value=20, value=5, step=1)

        if st.button("Start Bounded Live Capture", type="primary"):
            capture = capture_live_flows(
                interface=chosen_iface,
                packet_count=int(pkt_count),
                timeout_sec=int(timeout_sec),
            )
            if capture.error_message:
                st.error(capture.error_message)
            elif capture.flows_df.empty:
                st.warning(
                    f"Captured {capture.packets_captured} packets on `{chosen_iface}`, "
                    "but no IPv4 TCP/UDP/ICMP flows were extracted within the timeout."
                )
            else:
                engine = _get_configured_engine()
                with get_db_session(settings.database_url) as session:
                    summary = process_flow_batch(
                        session=session,
                        df=capture.flows_df,
                        engine=engine,
                        source_mode=f"live_capture:{chosen_iface}",
                    )
                    log_audit_event(
                        session,
                        actor=st.session_state.get("admin_username", "admin"),
                        action="LIVE_CAPTURE_EXECUTED",
                        target_type="interface",
                        target_id=chosen_iface,
                        details=f"Captured {capture.packets_captured} pkts -> {summary.flows_processed} flows, alerts={summary.alerts_created}",
                    )
                st.session_state["monitoring_mode"] = f"Live Capture ({chosen_iface})"
                st.success(
                    f"Live capture on `{chosen_iface}`: {capture.packets_captured} packets -> "
                    f"{summary.flows_processed} flows analysed, {summary.alerts_created} alerts generated."
                )

    st.divider()
    st.subheader("Analysed Traffic Flows")
    with get_db_session(settings.database_url) as session:
        recent_flows = list_recent_flows(session, limit=150)
        total_flows_in_db = get_dashboard_summary(session)["total_flows"]

    if not recent_flows:
        st.caption("No traffic flows recorded yet.")
        return

    flow_rows = [
        {
            "Time": f.timestamp.strftime("%Y-%m-%d %H:%M:%S") if f.timestamp else "",
            "Mode": f.source_mode,
            "Source IP": f.source_ip,
            "Src Port": f.source_port,
            "Destination IP": f.destination_ip,
            "Dst Port": f.destination_port,
            "Protocol": f.protocol,
            "Packets": f.packet_count,
            "Bytes": f.byte_count,
            "Pkt Rate (/s)": round(f.packet_rate, 1),
            "Direction": f.direction,
            "Detection Status": f.detection_status,
            "Prediction": f.predicted_category,
            "Attack Prob.": f"{float(getattr(f, 'attack_probability', 0.0)):.1%}",
            "Class Conf.": f"{f.confidence:.1%}",
            "Anomaly": round(f.anomaly_score, 3),
        }
        for f in recent_flows
    ]
    df_view = pd.DataFrame(flow_rows)

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Displayed Flows", len(df_view), f"Recent window (DB total: {total_flows_in_db:,})", "blue")
    with k2:
        render_kpi_card(
            "Peak Packet Rate",
            f"{df_view['Pkt Rate (/s)'].max():,.1f}/s",
            "Observed across recent flows",
            "cyan",
        )
    with k3:
        mal_n = int((df_view["Prediction"] != "Benign").sum())
        render_kpi_card("Flagged in Window", mal_n, "Non-benign predictions", "red" if mal_n else "green")

    fig_rate = px.bar(
        df_view.head(50).iloc[::-1],
        x="Time",
        y="Pkt Rate (/s)",
        color="Prediction",
        title="Packet Rate Across Recent Analysed Flows",
    )
    st.plotly_chart(style_plotly_fig(fig_rate, height=280), use_container_width=True)
    st.dataframe(df_view, use_container_width=True, hide_index=True)
