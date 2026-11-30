"""Authorised Local Scapy Collector for IoT Sentinel AI.

Captures header-only packet metadata on an explicitly authorised local network interface,
aggregates flows without storing payloads, runs hybrid AI inference, and either:
1) Persists detections directly into a configured local/external DATABASE_URL (for cloud dashboard sync), or
2) Exports a sanitized flow CSV ready for upload in the Streamlit Cloud UI.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config.settings import get_settings
from src import get_logger
from src.database.connection import get_db_session, init_db
from src.database.repository import seed_default_settings
from src.detection.hybrid_engine import HybridDetectionEngine
from src.monitoring.packet_capture import capture_live_flows, list_network_interfaces
from src.security.audit_logger import log_audit_event
from src.services.alert_service import process_flow_batch

logger = get_logger(__name__)


def run_local_collector(
    interface: str,
    packet_count: int = 60,
    timeout_sec: int = 8,
    database_url: Optional[str] = None,
    export_csv: Optional[Path] = None,
) -> int:
    """Capture local header metadata and ship flow detections to DB or sanitized CSV."""
    settings = get_settings()
    capture = capture_live_flows(
        interface=interface,
        packet_count=packet_count,
        timeout_sec=timeout_sec,
    )
    if capture.error_message:
        logger.error("Collector capture error: %s", capture.error_message)
        print(f"ERROR: {capture.error_message}", file=sys.stderr)
        return 1

    if capture.flows_df.empty:
        print(
            f"Captured {capture.packets_captured} packets on '{interface}', "
            "but extracted 0 IPv4 TCP/UDP/ICMP flows."
        )
        return 0

    if export_csv is not None:
        export_csv.parent.mkdir(parents=True, exist_ok=True)
        capture.flows_df.to_csv(export_csv, index=False)
        print(
            f"Captured {capture.packets_captured} packets -> {len(capture.flows_df)} flows "
            f"exported to {export_csv}"
        )
        return 0

    target_db = database_url or settings.database_url
    init_db(target_db)
    engine = HybridDetectionEngine()
    with get_db_session(target_db) as session:
        seed_default_settings(session)
        summary = process_flow_batch(
            session=session,
            df=capture.flows_df,
            engine=engine,
            source_mode=f"remote_collector:{interface}",
        )
        log_audit_event(
            session=session,
            actor="local_collector",
            action="REMOTE_COLLECTOR_BATCH_INGESTED",
            target_type="interface",
            target_id=interface,
            details=(
                f"packets={capture.packets_captured}, flows={summary.flows_processed}, "
                f"classified={summary.classified_attacks}, anomalies={summary.unclassified_anomalies}"
            ),
        )
    print(
        f"Ingested {summary.flows_processed} flows from '{interface}' "
        f"(classified={summary.classified_attacks}, unclassified_anomalies={summary.unclassified_anomalies}, "
        f"alerts={summary.alerts_created})."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IoT Sentinel AI Local Scapy Collector")
    parser.add_argument("--list-interfaces", action="store_true", help="List available local interfaces and exit.")
    parser.add_argument("--interface", type=str, default="", help="Authorised network interface name to capture on.")
    parser.add_argument("--packet-count", type=int, default=60, help="Maximum packets per capture burst.")
    parser.add_argument("--timeout-sec", type=int, default=8, help="Capture timeout in seconds.")
    parser.add_argument("--database-url", type=str, default="", help="Optional external DB URL (e.g. postgresql://...).")
    parser.add_argument(
        "--export-csv",
        type=str,
        default="",
        help="Optional output CSV path for manual upload instead of DB ingestion.",
    )
    args = parser.parse_args(argv)

    if args.list_interfaces:
        for name in list_network_interfaces():
            print(name)
        return 0

    if not args.interface:
        parser.error("--interface is required unless --list-interfaces is specified.")

    csv_path = Path(args.export_csv) if args.export_csv else None
    if csv_path is None and not args.database_url:
        # Default behaviour writes to configured DATABASE_URL
        pass
    elif args.export_csv == "auto":
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        csv_path = get_settings().exports_dir / f"live_capture_{stamp}.csv"

    return run_local_collector(
        interface=args.interface,
        packet_count=args.packet_count,
        timeout_sec=args.timeout_sec,
        database_url=args.database_url or None,
        export_csv=csv_path,
    )


if __name__ == "__main__":
    raise SystemExit(main())
