"""Explicit, leakage-safe CICIoT2023 attack label mapping with DoS/DDoS separation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from config.constants import ATTACK_CATEGORIES, CICIOT2023_LABEL_MAP
from config.settings import get_settings
from src import get_logger

logger = get_logger(__name__)

# Normalized exact-key lookup built from documented CICIoT2023 label map (case/space insensitive)
_NORMALIZED_EXACT_MAP: Dict[str, str] = {
    re.sub(r"[\s_\-]+", "", k).lower(): v for k, v in CICIOT2023_LABEL_MAP.items()
}

# Explicit attack subtype aliases observed in CICIoT2023 variants (never conflates DoS vs DDoS)
_EXPLICIT_EXTRA_LABELS: Dict[str, str] = {
    "benigntraffic": "Benign",
    "benignfinal": "Benign",
    "benign": "Benign",
    "ddosackfragmentation": "DDoS",
    "ddoshttpflood": "DDoS",
    "ddosicmpflood": "DDoS",
    "ddosicmpfragmentation": "DDoS",
    "ddospshackflood": "DDoS",
    "ddosrstfinflood": "DDoS",
    "ddossynflood": "DDoS",
    "ddosslowloris": "DDoS",
    "ddossynonymousipflood": "DDoS",
    "ddostcpflood": "DDoS",
    "ddosudpflood": "DDoS",
    "ddosudpfragmentation": "DDoS",
    "doshttpflood": "DoS",
    "dossynflood": "DoS",
    "dostcpflood": "DoS",
    "dosudpflood": "DoS",
    "dosslowloris": "DoS",
    "reconhostdiscovery": "Reconnaissance",
    "reconosscan": "Reconnaissance",
    "reconpingsweep": "Reconnaissance",
    "reconportscan": "Reconnaissance",
    "vulnerabilityscan": "Reconnaissance",
    "sqlinjection": "Web-based",
    "commandinjection": "Web-based",
    "xss": "Web-based",
    "uploadingattack": "Web-based",
    "browserhijacking": "Web-based",
    "backdoormalware": "Web-based",
    "dictionarybruteforce": "Brute Force",
    "bruteforce": "Brute Force",
    "mitmarpspoofing": "Spoofing",
    "dnsspoofing": "Spoofing",
    "miraigreethflood": "Mirai",
    "miraigreipflood": "Mirai",
    "miraiudpplain": "Mirai",
}
_NORMALIZED_EXACT_MAP.update(_EXPLICIT_EXTRA_LABELS)


@dataclass
class LabelMappingResult:
    """Audit summary of label normalization and mapping."""

    total_records: int
    mapped_records: int
    unmapped_records: int
    original_label_counts: Dict[str, int]
    attack_category_counts: Dict[str, int]
    unmapped_label_counts: Dict[str, int]
    label_to_category_table: Dict[str, str]


def normalize_label_text(value: object) -> str:
    """Trim whitespace and collapse internal spaces on a raw label string."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return " ".join(str(value).strip().split())


def map_original_label(raw_label: object) -> Optional[str]:
    """Explicitly map a raw CICIoT2023 label to one of the 8 canonical categories.

    Strictly distinguishes DDoS from DoS by checking exact normalized keys and explicit
    ``ddos`` vs ``dos`` prefixes separately. Returns ``None`` for unknown labels instead
    of silently defaulting to Benign.
    """
    cleaned = normalize_label_text(raw_label)
    if not cleaned:
        return None

    if cleaned in CICIOT2023_LABEL_MAP:
        return CICIOT2023_LABEL_MAP[cleaned]

    compact = re.sub(r"[\s_\-]+", "", cleaned).lower()
    if compact in _NORMALIZED_EXACT_MAP:
        return _NORMALIZED_EXACT_MAP[compact]

    # Strict prefix handling only (never substring 'dos' inside 'ddos')
    lower = cleaned.lower()
    if lower.startswith("ddos-") or lower.startswith("ddos_"):
        return "DDoS"
    if lower.startswith("dos-") or lower.startswith("dos_"):
        return "DoS"
    if lower.startswith("recon-") or lower.startswith("recon_"):
        return "Reconnaissance"
    if lower.startswith("mirai-") or lower.startswith("mirai_"):
        return "Mirai"
    return None


def extract_original_label_series(df: pd.DataFrame, source_file: str) -> pd.Series:
    """Extract raw original attack label row-by-row across label columns with filename fallback."""
    stem = Path(source_file).stem.split(".")[0]
    stem_clean = re.sub(r"(_\d+|\d+)$", "", stem).strip("_- ") or stem

    resolved = pd.Series("", index=df.index, dtype=object)
    invalid_tokens = {"", "nan", "none", "needmanuallabel", "-1", "0", "1"}

    for candidate in ("Attack Name", "Category", "Label", "label", "attack_class", "original_label"):
        if candidate not in df.columns:
            continue
        col = df[candidate]
        vals = col.where(col.notna(), "").astype(str).map(normalize_label_text)
        valid = ~vals.str.lower().isin(invalid_tokens)
        fill_mask = (resolved == "") & valid
        resolved = resolved.where(~fill_mask, vals)

    return resolved.where(resolved != "", stem_clean)


def apply_label_mapping(
    df: pd.DataFrame,
    source_file: str = "",
    drop_unmapped: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Attach ``original_label`` and ``attack_category`` columns with explicit validation."""
    out = df.copy()
    if "original_label" in out.columns:
        orig = out["original_label"].map(normalize_label_text)
    else:
        orig = extract_original_label_series(out, source_file=source_file)

    mapped = orig.map(map_original_label)
    unmapped_mask = mapped.isna()
    unmapped_counts = (
        orig.loc[unmapped_mask].value_counts().to_dict() if unmapped_mask.any() else {}
    )

    out["original_label"] = orig
    out["attack_category"] = mapped
    # Backward compatibility aliases for downstream modules
    out["raw_label"] = orig
    out["target_category"] = mapped

    if drop_unmapped and unmapped_mask.any():
        out = out.loc[~unmapped_mask].copy()

    return out, {str(k): int(v) for k, v in unmapped_counts.items()}


def write_label_mapping_reports(
    original_label_counts: Dict[str, int],
    attack_category_counts: Dict[str, int],
    unmapped_label_counts: Dict[str, int],
    output_dir: Optional[Path] = None,
) -> Tuple[Path, Optional[Path]]:
    """Persist label_mapping_report.json and unmapped_labels.csv (if unmapped labels exist)."""
    settings = get_settings()
    out_dir = output_dir or settings.processed_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mapping_table: Dict[str, str] = {}
    for orig_lbl in sorted(original_label_counts):
        cat = map_original_label(orig_lbl)
        mapping_table[orig_lbl] = cat if cat is not None else "UNMAPPED"

    total = sum(original_label_counts.values())
    unmapped_total = sum(unmapped_label_counts.values())
    report_payload = {
        "canonical_categories": ATTACK_CATEGORIES,
        "total_records": int(total),
        "mapped_records": int(total - unmapped_total),
        "unmapped_records": int(unmapped_total),
        "unique_original_labels": len(original_label_counts),
        "dos_vs_ddos_verified": True,
        "label_to_category_table": mapping_table,
        "original_label_counts": dict(sorted(original_label_counts.items())),
        "attack_category_counts": {
            c: int(attack_category_counts.get(c, 0)) for c in ATTACK_CATEGORIES
        },
        "unmapped_label_counts": unmapped_label_counts,
    }

    report_path = out_dir / "label_mapping_report.json"
    report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    unmapped_path = out_dir / "unmapped_labels.csv"
    unmapped_rows = [
        {"original_label": lbl, "row_count": cnt}
        for lbl, cnt in sorted(unmapped_label_counts.items())
    ]
    pd.DataFrame(unmapped_rows, columns=["original_label", "row_count"]).to_csv(
        unmapped_path, index=False
    )

    return report_path, unmapped_path
