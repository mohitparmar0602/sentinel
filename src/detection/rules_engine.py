"""Deterministic cybersecurity traffic rules to complement ML predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class RuleEvaluation:
    """Output of evaluating deterministic network security heuristics on a flow."""

    rule_hits: List[str]
    suggested_category: str | None
    score_boost: float
    evidence_notes: List[str]


def _num(flow: Dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for k in keys:
        val = flow.get(k)
        if val is not None:
            try:
                fval = float(val)
                if fval == fval:  # not NaN
                    return fval
            except (TypeError, ValueError):
                continue
    return default


def evaluate_traffic_rules(flow: Dict[str, Any]) -> RuleEvaluation:
    """Evaluate deterministic flow-level heuristics without altering raw packets."""
    hits: List[str] = []
    notes: List[str] = []
    suggested: str | None = None
    boost = 0.0

    pkt_rate = _num(flow, "Flow Packets/s", "packet_rate")
    byte_rate = _num(flow, "Flow Bytes/s")
    total_pkts = _num(flow, "Total Fwd Packet", "packet_count") + _num(flow, "Total Bwd packets")
    syn_count = _num(flow, "SYN Flag Count")
    ack_count = _num(flow, "ACK Flag Count")
    rst_count = _num(flow, "RST Flag Count")
    dst_port = int(_num(flow, "Dst Port", "destination_port"))
    proto = str(flow.get("Protocol", flow.get("protocol", ""))).upper()
    avg_pkt_size = _num(flow, "Average Packet Size", "Packet Length Mean")

    # 1. Volumetric packet flood
    if pkt_rate >= 1000.0 or byte_rate >= 1_000_000.0:
        hits.append("VOLUMETRIC_FLOOD_RATE")
        notes.append(f"High packet/byte rate ({pkt_rate:.1f} pkt/s, {byte_rate:.0f} B/s)")
        boost += 0.25
        suggested = suggested or "DDoS"

    # 2. SYN flood / half-open handshake imbalance
    if syn_count >= 3 and ack_count == 0:
        hits.append("SYN_FLOOD_IMBALANCE")
        notes.append(f"Unacknowledged SYN burst (SYN={int(syn_count)}, ACK=0)")
        boost += 0.22
        suggested = suggested or "DoS"

    # 3. Mirai-like Telnet / GRE / Botnet scan activity
    if dst_port in {23, 2323} or proto in {"47", "GRE"}:
        hits.append("MIRAI_BOTNET_PORT_OR_GRE")
        notes.append(f"Targeted botnet service/protocol (DstPort={dst_port}, Proto={proto})")
        boost += 0.22
        suggested = suggested or "Mirai"

    # 4. Reconnaissance port/host scan signature (many resets or tiny probe packets)
    if (rst_count >= 2 and total_pkts <= 6) or (0 < avg_pkt_size <= 64 and pkt_rate >= 200 and syn_count >= 1 and ack_count == 0):
        hits.append("RECON_PROBE_SIGNATURE")
        notes.append(f"Short probe/reset pattern (DstPort={dst_port}, AvgPkt={avg_pkt_size:.1f}B)")
        boost += 0.16
        suggested = suggested or "Reconnaissance"

    # 5. Brute-force targeted authentication ports
    if dst_port in {21, 22, 3389, 5900} and total_pkts >= 15 and pkt_rate >= 20:
        hits.append("AUTH_PORT_BRUTE_BURST")
        notes.append(f"Repeated connection attempts to auth port {dst_port}")
        boost += 0.15
        suggested = suggested or "Brute Force"

    # 6. Web-layer target port with anomalous burst
    if dst_port in {80, 443, 8080, 8443} and pkt_rate >= 400 and total_pkts >= 20:
        hits.append("WEB_SERVICE_BURST")
        notes.append(f"Elevated request burst targeting web port {dst_port}")
        boost += 0.12

    return RuleEvaluation(
        rule_hits=hits,
        suggested_category=suggested,
        score_boost=min(boost, 0.45),
        evidence_notes=notes,
    )
