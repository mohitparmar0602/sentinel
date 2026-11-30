"""Device inventory, topology graph construction, and controlled containment service."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from src.database.models import Device, TrafficFlow
from src.database.repository import list_devices, update_device_containment
from src.security.audit_logger import log_audit_event

PORT_TO_SERVICE: Dict[int, Tuple[str, str]] = {
    21: ("FTP", "Network Storage"),
    22: ("SSH", "Managed Gateway"),
    23: ("Telnet", "Legacy IoT Sensor"),
    53: ("DNS", "IoT Hub / Resolver"),
    80: ("HTTP", "Smart Web Device"),
    443: ("HTTPS", "Cloud-Connected IoT"),
    554: ("RTSP", "IP Camera"),
    1883: ("MQTT", "Telemetry Sensor"),
    8883: ("MQTTS", "Telemetry Sensor"),
    502: ("Modbus", "Industrial PLC"),
    8080: ("HTTP-Alt", "Smart Controller"),
}


def infer_device_metadata(dst_port: int, src_ip: str) -> Tuple[str, Optional[str], str]:
    """Infer plausible IoT device category, observed service, and readable name from flow traits."""
    service, category = PORT_TO_SERVICE.get(int(dst_port), (f"Port-{dst_port}", "IoT Endpoint"))
    last_octet = src_ip.split(".")[-1] if "." in src_ip else src_ip[-4:]
    prefix = category.split()[0]
    return category, service if dst_port > 0 else None, f"IoT-{prefix}-{last_octet}"


def request_device_containment(
    session: Session,
    device_id: int,
    quarantine: bool,
    admin_username: str,
    reason: str,
) -> Optional[Device]:
    """Execute an administrator-approved simulated device quarantine with mandatory audit logging."""
    device = update_device_containment(session, device_id=device_id, quarantine=quarantine)
    if device is None:
        return None
    action = "SIMULATED_QUARANTINE_ENABLED" if quarantine else "SIMULATED_QUARANTINE_RELEASED"
    log_audit_event(
        session=session,
        actor=admin_username,
        action=action,
        target_type="device",
        target_id=str(device.id),
        details=f"Device {device.device_name} ({device.ip_address}): {reason}",
    )
    return device


def build_network_topology(session: Session, max_edges: int = 80) -> nx.Graph:
    """Build a NetworkX graph connecting monitored IoT devices and observed peer endpoints."""
    graph = nx.Graph()
    devices = list_devices(session)
    device_by_ip = {d.ip_address: d for d in devices}

    graph.add_node(
        "IoT-Gateway",
        node_type="gateway",
        risk_state="Normal",
        label="IoT Gateway",
        alerts=0,
    )

    for dev in devices[:40]:
        graph.add_node(
            dev.ip_address,
            node_type="device",
            risk_state=dev.risk_state,
            label=f"{dev.device_name}\n({dev.ip_address})",
            alerts=dev.alert_count,
        )
        graph.add_edge("IoT-Gateway", dev.ip_address, protocol="LAN", malicious=False)

    flows = list(
        session.scalars(
            select(TrafficFlow).order_by(desc(TrafficFlow.id)).limit(max_edges)
        ).all()
    )
    for flow in flows:
        if flow.source_ip not in graph:
            dev = device_by_ip.get(flow.source_ip)
            graph.add_node(
                flow.source_ip,
                node_type="device" if dev else "peer",
                risk_state=dev.risk_state if dev else ("High Risk" if flow.is_malicious else "Normal"),
                label=dev.device_name if dev else flow.source_ip,
                alerts=dev.alert_count if dev else (1 if flow.is_malicious else 0),
            )
        if flow.destination_ip not in graph:
            graph.add_node(
                flow.destination_ip,
                node_type="external",
                risk_state="Warning" if flow.is_malicious else "Normal",
                label=flow.destination_ip,
                alerts=0,
            )
        graph.add_edge(
            flow.source_ip,
            flow.destination_ip,
            protocol=flow.protocol,
            malicious=flow.is_malicious,
        )
    return graph
