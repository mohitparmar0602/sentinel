"""Convert packet metadata (without payloads) into flow-level records matching the ML schema."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


def extract_flows_from_packets(packets: Iterable[Any]) -> pd.DataFrame:
    """Aggregate Scapy packet metadata into bidirectional flow statistics.

    Explicitly inspects headers only (IP, TCP/UDP/ICMP ports, lengths, timestamps, flags).
    Never reads or stores packet payloads or credentials.
    """
    try:
        from scapy.layers.inet import ICMP, IP, TCP, UDP
    except ImportError:  # pragma: no cover
        return pd.DataFrame()

    buckets: Dict[Tuple[str, str, int, int, int], List[Dict[str, Any]]] = defaultdict(list)

    for pkt in packets:
        if not pkt.haslayer(IP):
            continue
        ip = pkt[IP]
        src_ip = str(ip.src)
        dst_ip = str(ip.dst)
        proto_num = int(ip.proto)
        pkt_len = int(len(pkt))
        ts = float(getattr(pkt, "time", datetime.now(timezone.utc).timestamp()))

        src_port, dst_port = 0, 0
        flags = {"F": 0, "S": 0, "R": 0, "P": 0, "A": 0, "U": 0}
        if pkt.haslayer(TCP):
            tcp = pkt[TCP]
            src_port = int(tcp.sport)
            dst_port = int(tcp.dport)
            flag_str = str(tcp.flags)
            for ch in flags:
                if ch in flag_str:
                    flags[ch] = 1
        elif pkt.haslayer(UDP):
            udp = pkt[UDP]
            src_port = int(udp.sport)
            dst_port = int(udp.dport)
        elif pkt.haslayer(ICMP):
            proto_num = 1

        # Canonical bidirectional key; track forward direction relative to first packet
        ep_a = (src_ip, src_port)
        ep_b = (dst_ip, dst_port)
        if ep_a <= ep_b:
            key = (src_ip, dst_ip, src_port, dst_port, proto_num)
            is_fwd = True
        else:
            key = (dst_ip, src_ip, dst_port, src_port, proto_num)
            is_fwd = False

        buckets[key].append(
            {
                "ts": ts,
                "len": pkt_len,
                "is_fwd": is_fwd,
                "flags": flags,
            }
        )

    rows: List[Dict[str, Any]] = []
    for (src_ip, dst_ip, src_port, dst_port, proto_num), pkts in buckets.items():
        pkts.sort(key=lambda x: x["ts"])
        times = [p["ts"] for p in pkts]
        lengths = [p["len"] for p in pkts]
        duration_sec = max(times[-1] - times[0], 1e-6) if len(times) > 1 else 1e-3
        duration_us = duration_sec * 1_000_000.0

        fwd_pkts = [p for p in pkts if p["is_fwd"]]
        bwd_pkts = [p for p in pkts if not p["is_fwd"]]
        iats = np.diff(times) * 1_000_000.0 if len(times) > 1 else np.array([0.0])

        total_bytes = sum(lengths)
        fwd_bytes = sum(p["len"] for p in fwd_pkts)
        bwd_bytes = sum(p["len"] for p in bwd_pkts)

        rows.append(
            {
                "Src IP": src_ip,
                "Dst IP": dst_ip,
                "Src Port": src_port,
                "Dst Port": dst_port,
                "Protocol": proto_num,
                "Timestamp": datetime.fromtimestamp(times[0], tz=timezone.utc).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "Flow Duration": round(duration_us, 2),
                "Total Fwd Packet": len(fwd_pkts),
                "Total Bwd packets": len(bwd_pkts),
                "Total Length of Fwd Packet": fwd_bytes,
                "Total Length of Bwd Packet": bwd_bytes,
                "Flow Bytes/s": round(total_bytes / duration_sec, 2),
                "Flow Packets/s": round(len(pkts) / duration_sec, 2),
                "Flow IAT Mean": float(np.mean(iats)),
                "Flow IAT Std": float(np.std(iats)),
                "Flow IAT Max": float(np.max(iats)),
                "Flow IAT Min": float(np.min(iats)),
                "Fwd Packets/s": round(len(fwd_pkts) / duration_sec, 2),
                "Bwd Packets/s": round(len(bwd_pkts) / duration_sec, 2),
                "Packet Length Min": float(np.min(lengths)),
                "Packet Length Max": float(np.max(lengths)),
                "Packet Length Mean": float(np.mean(lengths)),
                "Packet Length Std": float(np.std(lengths)),
                "Average Packet Size": float(np.mean(lengths)),
                "FIN Flag Count": sum(p["flags"]["F"] for p in pkts),
                "SYN Flag Count": sum(p["flags"]["S"] for p in pkts),
                "RST Flag Count": sum(p["flags"]["R"] for p in pkts),
                "PSH Flag Count": sum(p["flags"]["P"] for p in pkts),
                "ACK Flag Count": sum(p["flags"]["A"] for p in pkts),
                "URG Flag Count": sum(p["flags"]["U"] for p in pkts),
                "Down/Up Ratio": round(len(bwd_pkts) / max(len(fwd_pkts), 1), 3),
                "Fwd Header Length": len(fwd_pkts) * 20,
                "Bwd Header Length": len(bwd_pkts) * 20,
                "FWD Init Win Bytes": 0.0,
                "Bwd Init Win Bytes": 0.0,
                "Active Mean": 0.0,
                "Idle Mean": 0.0,
            }
        )
    return pd.DataFrame(rows)
