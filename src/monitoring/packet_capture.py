"""Authorised live network interface packet metadata capture using Scapy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd
import psutil

from src import get_logger
from src.monitoring.flow_extractor import extract_flows_from_packets

logger = get_logger(__name__)


@dataclass
class LiveCaptureResult:
    """Outcome of a bounded live packet metadata capture attempt."""

    interface: str
    packets_captured: int
    flows_df: pd.DataFrame
    error_message: Optional[str] = None


def list_network_interfaces() -> List[str]:
    """Return available local network interface names for explicit administrator selection."""
    addrs = psutil.net_if_addrs()
    stats = psutil.net_if_stats()
    active = [name for name in addrs if stats.get(name) and stats[name].isup]
    return active or list(addrs.keys())


def get_capture_capability_status() -> tuple[bool, str]:
    """Report whether Scapy packet sniffing dependencies are importable in this runtime."""
    try:
        import scapy.all  # type: ignore  # noqa: F401
        return True, "Scapy header metadata collector ready (requires OS capture permissions / Npcap on Windows)."
    except Exception as exc:
        return False, f"Scapy unavailable in this environment: {exc}. Use Dataset Simulation / CSV Upload Mode."


def capture_live_flows(
    interface: str,
    packet_count: int = 40,
    timeout_sec: int = 5,
) -> LiveCaptureResult:
    """Capture packet header metadata on an explicitly selected local network interface.

    Only collects packet metadata (headers, ports, sizes, TCP flags, timestamps).
    Requires appropriate OS capture privileges (e.g., Npcap on Windows).
    """
    if not interface:
        return LiveCaptureResult(
            interface="",
            packets_captured=0,
            flows_df=pd.DataFrame(),
            error_message="No network interface selected for authorised live capture.",
        )

    try:
        from scapy.all import sniff  # type: ignore

        packets = sniff(
            iface=interface,
            count=max(1, int(packet_count)),
            timeout=max(1, int(timeout_sec)),
            store=True,
        )
        flows_df = extract_flows_from_packets(packets)
        return LiveCaptureResult(
            interface=interface,
            packets_captured=len(packets),
            flows_df=flows_df,
        )
    except PermissionError as exc:
        logger.warning("Live capture permission denied on %s: %s", interface, exc)
        return LiveCaptureResult(
            interface=interface,
            packets_captured=0,
            flows_df=pd.DataFrame(),
            error_message=(
                f"Capture permission denied on '{interface}'. Run with administrator privileges "
                "or use Dataset Simulation Mode."
            ),
        )
    except Exception as exc:
        logger.warning("Live capture unavailable on %s: %s", interface, exc)
        return LiveCaptureResult(
            interface=interface,
            packets_captured=0,
            flows_df=pd.DataFrame(),
            error_message=(
                f"Live packet capture could not start on '{interface}': {exc}. "
                "Ensure Npcap/libpcap is installed and the interface is active, or switch to Simulation Mode."
            ),
        )
