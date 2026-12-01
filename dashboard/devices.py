"""Page 3 — IoT Device Inventory, Topology Map, and Device Detail View."""

from __future__ import annotations

import json

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import get_settings
from dashboard.components import render_kpi_card, render_page_header
from dashboard.styles import style_plotly_fig
from src.database.connection import get_db_session
from src.database.repository import list_alerts, list_devices, list_recent_flows
from src.services.device_service import LOCAL_ASSET_ROLES, build_network_topology, request_device_containment
from src.services.report_service import format_report_timestamps


def _render_topology_chart(graph: nx.Graph) -> go.Figure:
    """Render an interactive Plotly network topology graph highlighting risky IoT nodes."""
    pos = nx.spring_layout(graph, seed=42, k=0.75)

    normal_x, normal_y, alert_x, alert_y = [], [], [], []
    for u, v, data in graph.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if data.get("malicious"):
            alert_x.extend([x0, x1, None])
            alert_y.extend([y0, y1, None])
        else:
            normal_x.extend([x0, x1, None])
            normal_y.extend([y0, y1, None])

    fig = go.Figure()
    if normal_x:
        fig.add_trace(
            go.Scatter(
                x=normal_x,
                y=normal_y,
                mode="lines",
                line=dict(width=1.0, color="#334155"),
                hoverinfo="none",
                name="Normal Link",
            )
        )
    if alert_x:
        fig.add_trace(
            go.Scatter(
                x=alert_x,
                y=alert_y,
                mode="lines",
                line=dict(width=1.8, color="#EF4444"),
                hoverinfo="none",
                name="Suspicious Traffic",
            )
        )

    node_x, node_y, node_color, node_text, node_size = [], [], [], [], []
    color_map = {
        "Normal": "#10B981",
        "Warning": "#F59E0B",
        "High Risk": "#EF4444",
        "Quarantined (Simulated)": "#8B5CF6",
    }
    for node, attrs in graph.nodes(data=True):
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        risk = attrs.get("risk_state", "Normal")
        if attrs.get("node_type") == "gateway":
            node_color.append("#06B6D4")
            node_size.append(24)
        else:
            node_color.append(color_map.get(risk, "#3B82F6"))
            node_size.append(16 if attrs.get("node_type") == "device" else 11)
        node_text.append(
            f"{attrs.get('label', node)}<br>Risk: {risk}<br>Alerts: {attrs.get('alerts', 0)}"
        )

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers",
            marker=dict(size=node_size, color=node_color, line=dict(width=1.5, color="#FFFFFF")),
            text=node_text,
            hoverinfo="text",
            name="Network Nodes",
        )
    )
    fig.update_layout(
        title="IoT Network Communication Topology",
        showlegend=True,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return style_plotly_fig(fig, height=390)


def render_devices_page() -> None:
    """Render IoT device inventory, topology graph, and per-device traffic/alert drilldown."""
    settings = get_settings()
    render_page_header(
        "IoT Device Inventory & Topology",
        "Asset visibility, risk posture, network relationships, and admin-approved containment",
    )

    with get_db_session(settings.database_url) as session:
        devices = list_devices(session)
        graph = build_network_topology(session)

    total = len(devices)
    local_count = sum(1 for d in devices if d.device_category in LOCAL_ASSET_ROLES)
    ext_count = total - local_count
    high_risk = sum(1 for d in devices if d.risk_state in {"High Risk", "Warning"})
    quarantined = sum(1 for d in devices if d.is_quarantined)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Local Endpoints / Reg.", local_count, f"External / DNS peers: {ext_count}", "cyan")
    with c2:
        render_kpi_card("Total Unique Assets", total, "Private + Public endpoints", "green")
    with c3:
        render_kpi_card("At Risk / Warning", high_risk, "Suspicious activity", "red" if high_risk else "green")
    with c4:
        render_kpi_card("Quarantined (Sim)", quarantined, "Controlled isolation", "amber")

    if not devices:
        st.info("No IoT devices discovered yet. Replay or capture traffic in Live Network Monitoring.")
        return

    st.plotly_chart(_render_topology_chart(graph), use_container_width=True)

    st.subheader("Registered Network Assets & Peers")
    tz_name = getattr(settings, "app_timezone", "Asia/Kolkata")
    tz_abbr = format_report_timestamps(timezone_name=tz_name)["tz_abbr"]
    table_rows = [
        {
            "ID": d.id,
            "Unique Asset Name": d.device_name,
            "IP Address": d.ip_address,
            "Scope": "Local" if d.device_category in LOCAL_ASSET_ROLES else "External",
            "Asset Role": d.device_category,
            "Protocols": d.protocol,
            "Observed Services": ", ".join(json.loads(d.observed_services or "[]")) or "—",
            f"First Seen ({tz_abbr})": format_report_timestamps(d.first_seen, tz_name)["local_iso"] if d.first_seen else "",
            f"Last Seen ({tz_abbr})": format_report_timestamps(d.last_seen, tz_name)["local_iso"] if d.last_seen else "",
            "Flows": d.total_flows,
            "Alerts": d.alert_count,
            "Risk State": d.risk_state,
        }
        for d in devices
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Device Detail & Controlled Containment")
    device_options = {f"{d.device_name} ({d.ip_address}) — {d.risk_state}": d for d in devices}
    selected_label = st.selectbox("Inspect Device", list(device_options.keys()))
    dev = device_options[selected_label]

    col_meta, col_ctrl = st.columns([2, 1])
    with col_meta:
        st.markdown(
            f"""
            <div class="panel-box">
                <strong>{dev.device_name}</strong> &nbsp; <span class="mono">{dev.ip_address}</span><br/>
                Category: <strong>{dev.device_category}</strong> | Protocols: <strong>{dev.protocol}</strong> |
                Risk State: <strong>{dev.risk_state}</strong><br/>
                Total Flows: <strong>{dev.total_flows}</strong> | Total Alerts: <strong>{dev.alert_count}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_ctrl:
        reason = st.text_input("Containment justification", value="Administrator review containment action")
        if not dev.is_quarantined:
            if st.button("Quarantine Device", type="primary", use_container_width=True):
                with get_db_session(settings.database_url) as session:
                    request_device_containment(
                        session,
                        device_id=dev.id,
                        quarantine=True,
                        admin_username=st.session_state.get("admin_username", "admin"),
                        reason=reason,
                    )
                st.success(f"Simulated quarantine activated for {dev.device_name}.")
                st.rerun()
        else:
            if st.button("Release Quarantine (Sim)", use_container_width=True):
                with get_db_session(settings.database_url) as session:
                    request_device_containment(
                        session,
                        device_id=dev.id,
                        quarantine=False,
                        admin_username=st.session_state.get("admin_username", "admin"),
                        reason=reason,
                    )
                st.success(f"Released simulated quarantine for {dev.device_name}.")
                st.rerun()

    with get_db_session(settings.database_url) as session:
        dev_flows = list_recent_flows(session, device_id=dev.id, limit=50)
        dev_alerts = list_alerts(session, device_id=dev.id, limit=50)

    c_df, c_da = st.columns(2)
    with c_df:
        st.markdown("**Device Traffic History**")
        if dev_flows:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            f"Time ({tz_abbr})": format_report_timestamps(f.timestamp, tz_name)["local_iso"] if f.timestamp else "",
                            "Dst IP": f.destination_ip,
                            "Dst Port": f.destination_port,
                            "Proto": f.protocol,
                            "Rate": round(f.packet_rate, 1),
                            "Pred": f.predicted_category,
                        }
                        for f in dev_flows
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No flows logged for this device.")
    with c_da:
        st.markdown("**Associated Alerts**")
        if dev_alerts:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": a.alert_uid,
                            "Type": a.detection_status,
                            "Category": a.predicted_category,
                            "Severity": a.severity,
                            "Conf": f"{a.model_confidence:.0%}",
                            "Status": a.status,
                        }
                        for a in dev_alerts
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No alerts associated with this device.")
