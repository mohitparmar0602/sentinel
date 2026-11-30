"""Device inventory, topology graph construction, and controlled containment service."""

from __future__ import annotations

import hashlib
import ipaddress
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from src.database.models import Device, TrafficFlow
from src.database.repository import list_devices, update_device_containment
from src.security.audit_logger import log_audit_event

PUBLIC_DNS_IPS = {
    "8.8.8.8": "Google DNS",
    "8.8.4.4": "Google DNS",
    "1.1.1.1": "Cloudflare DNS",
    "1.0.0.1": "Cloudflare DNS",
    "9.9.9.9": "Quad9 DNS",
    "208.67.222.222": "OpenDNS",
    "208.67.220.220": "OpenDNS",
}

SERVER_PORTS = {20, 21, 22, 25, 80, 110, 123, 143, 443, 465, 587, 993, 1883, 8080, 8443, 8883}

PORT_TO_SERVICE: Dict[int, Tuple[str, str]] = {
    21: ("FTP", "Network Storage"),
    22: ("SSH", "Managed Gateway"),
    23: ("Telnet", "Legacy IoT Sensor"),
    53: ("DNS", "DNS Service"),
    80: ("HTTP", "Web Service"),
    443: ("HTTPS", "Cloud / HTTPS"),
    554: ("RTSP", "IP Camera"),
    1883: ("MQTT", "Telemetry Sensor"),
    8883: ("MQTTS", "Telemetry Sensor"),
    502: ("Modbus", "Industrial PLC"),
    8080: ("HTTP-Alt", "Smart Controller"),
}


LOCAL_ASSET_ROLES = {
    "Local Endpoint",
    "Local Endpoints",
    "Registered IoT Device",
    "Registered IoT Devices",
    "Registered Gateway",
    "Registered Gateways",
    "Local IoT Devices",
    "Local Gateways",
}


def classify_ip_asset(
    ip_str: str,
    port: int = 0,
    asset_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Classify an IP address honestly without assuming every private IP is a verified IoT device."""
    clean_ip = (ip_str or "").strip()
    port_num = int(port or 0)
    service, _ = PORT_TO_SERVICE.get(port_num, (f"Port-{port_num}" if port_num > 0 else "Flow", "Endpoint"))

    meta = asset_metadata or {}
    reg_role = str(meta.get("registered_role") or meta.get("verified_device_role") or "").strip()
    reg_name = str(meta.get("registered_device_name") or meta.get("verified_device_name") or "").strip()

    try:
        addr = ipaddress.ip_address(clean_ip)
    except ValueError:
        short_hash = hashlib.sha1(clean_ip.encode("utf-8")).hexdigest()[:4]
        return {
            "asset_role": "Unknown Endpoint",
            "is_local": False,
            "is_critical_asset": False,
            "service": service if port_num > 0 else None,
            "device_name": f"Unknown-EP-{short_hash}",
            "location": "Unclassified Segment",
        }

    ip_slug = clean_ip.replace(".", "-").replace(":", "-")

    if reg_role in {"Registered IoT Device", "IoT Device"}:
        return {
            "asset_role": "Registered IoT Device",
            "is_local": True,
            "is_critical_asset": True,
            "service": service if port_num > 0 else None,
            "device_name": reg_name or f"IoT-Reg-{ip_slug}",
            "location": str(meta.get("location") or "Verified IoT Inventory"),
        }
    if reg_role in {"Registered Gateway", "Gateway"}:
        return {
            "asset_role": "Registered Gateway",
            "is_local": True,
            "is_critical_asset": True,
            "service": service if port_num > 0 else "Routing",
            "device_name": reg_name or f"GW-Reg-{ip_slug}",
            "location": str(meta.get("location") or "Verified Gateway Inventory"),
        }

    if clean_ip in PUBLIC_DNS_IPS:
        provider = PUBLIC_DNS_IPS[clean_ip].replace(" ", "")
        return {
            "asset_role": "Public DNS",
            "is_local": False,
            "is_critical_asset": False,
            "service": "DNS",
            "device_name": f"DNS-{provider}-{ip_slug}",
            "location": "External Internet",
        }

    if addr.is_private or addr.is_link_local or addr.is_loopback:
        return {
            "asset_role": "Local Endpoint",
            "is_local": True,
            "is_critical_asset": True,
            "service": service if port_num > 0 else None,
            "device_name": f"Local-EP-{ip_slug}",
            "location": "Local Private Subnet (Unverified Role)",
        }

    if addr.is_global:
        if port_num == 53:
            return {
                "asset_role": "Public DNS",
                "is_local": False,
                "is_critical_asset": False,
                "service": "DNS",
                "device_name": f"DNS-Resolver-{ip_slug}",
                "location": "External Internet",
            }
        return {
            "asset_role": "External Peer",
            "is_local": False,
            "is_critical_asset": False,
            "service": service if port_num > 0 else None,
            "device_name": f"ExtPeer-{ip_slug}",
            "location": "External Internet",
        }

    return {
        "asset_role": "Unknown Endpoint",
        "is_local": False,
        "is_critical_asset": False,
        "service": service if port_num > 0 else None,
        "device_name": f"Unknown-EP-{ip_slug}",
        "location": "Special / Multicast",
    }


def infer_device_metadata(dst_port: int, src_ip: str) -> Tuple[str, Optional[str], str]:
    """Return (asset_category, observed_service, unique_device_name) using IP scope and port context."""
    info = classify_ip_asset(src_ip, dst_port)
    return info["asset_role"], info["service"], info["device_name"]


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

    local_roles = LOCAL_ASSET_ROLES
    for dev in devices[:40]:
        is_local = dev.device_category in local_roles
        graph.add_node(
            dev.ip_address,
            node_type="device" if is_local else "external",
            risk_state=dev.risk_state,
            label=f"{dev.device_name}\n({dev.ip_address})",
            alerts=dev.alert_count,
        )
        if is_local:
            graph.add_edge("IoT-Gateway", dev.ip_address, protocol="LAN", malicious=False)

    flows = list(
        session.scalars(
            select(TrafficFlow).order_by(desc(TrafficFlow.id)).limit(max_edges)
        ).all()
    )
    for flow in flows:
        if flow.source_ip not in graph:
            dev = device_by_ip.get(flow.source_ip)
            is_local = dev.device_category in local_roles if dev else classify_ip_asset(flow.source_ip)["is_local"]
            graph.add_node(
                flow.source_ip,
                node_type="device" if is_local else "external",
                risk_state=dev.risk_state if dev else ("High Risk" if flow.is_malicious else "Normal"),
                label=dev.device_name if dev else flow.source_ip,
                alerts=dev.alert_count if dev else (1 if flow.is_malicious else 0),
            )
        if flow.destination_ip not in graph:
            dst_info = classify_ip_asset(flow.destination_ip, flow.destination_port)
            graph.add_node(
                flow.destination_ip,
                node_type="device" if dst_info["is_local"] else "external",
                risk_state="Warning" if flow.is_malicious else "Normal",
                label=f"{dst_info['device_name']}\n({flow.destination_ip})",
                alerts=0,
            )
        graph.add_edge(
            flow.source_ip,
            flow.destination_ip,
            protocol=flow.protocol,
            malicious=flow.is_malicious,
        )
    return graph
