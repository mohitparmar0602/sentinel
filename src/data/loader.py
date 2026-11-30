"""Dataset loading, HuggingFace CICIoT2023 subset fetching, and schema inspection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from config.constants import ATTACK_CATEGORIES, CICIOT2023_LABEL_MAP
from config.settings import get_settings
from src import get_logger
from src.data.inspect_dataset import discover_csv_files
from src.data.label_mapper import extract_original_label_series, map_original_label

logger = get_logger(__name__)

# Curated multi-session subset from somnath0100/CICIoT2023Small covering all 8 canonical classes
DEFAULT_HF_REPO = "somnath0100/CICIoT2023Small"
DEFAULT_SUBSET_FILES: List[str] = [
    # Benign (multiple capture files)
    "CSVS/Benign_Final/Benign_3.csv",
    "CSVS/Benign_Final/Benign_1.csv",
    # DoS
    "CSVS/DoS-UDP_Flood/DoS-UDP_Flood16.pcap_Flow.csv",
    "CSVS/DoS-UDP_Flood/DoS-UDP_Flood15.pcap_Flow.csv",
    # DDoS (multiple flood/fragmentation types)
    "CSVS/DDoS-ICMP_Flood/DDoS-ICMP_Flood_18.csv",
    "CSVS/DDoS-ICMP_Fragmentation/DDoS-ICMP_Fragmentation_11.csv",
    "CSVS/DDoS-UDP_Flood/DDoS-UDP_Flood20.pcap_Flow.csv",
    "CSVS/DDoS-UDP_Fragmentation/DDoS-UDP_Fragmentation9.pcap_Flow.csv",
    # Reconnaissance
    "CSVS/Recon-PingSweep/Recon-PingSweep.pcap_Flow.csv",
    "CSVS/Recon-OSScan/Recon-OSScan.pcap_Flow.csv",
    # Web-based (all 5 web attack types)
    "CSVS/Backdoor_Malware/Backdoor_Malware_1.csv",
    "CSVS/BrowserHijacking/BrowserHijacking_1.csv",
    "CSVS/CommandInjection/CommandInjection_1.csv",
    "CSVS/SqlInjection/SqlInjection.pcap_Flow.csv",
    "CSVS/XSS/XSS.pcap_Flow.csv",
    # Brute Force
    "CSVS/DictionaryBruteForce/DictionaryBruteForce.pcap_Flow.csv",
    # Spoofing
    "CSVS/MITM-ArpSpoofing/MITM-ArpSpoofing1.pcap_Flow.csv",
    "CSVS/DNS_Spoofing/DNS_Spoofing.pcap_Flow.csv",
    # Mirai (all 3 Mirai botnet variants)
    "CSVS/Mirai-greeth_flood/Mirai-greeth_flood25.pcap_Flow.csv",
    "CSVS/Mirai-greip_flood/Mirai-greip_flood21.pcap_Flow.csv",
    "CSVS/Mirai-udpplain/Mirai-udpplain11.pcap_Flow.csv",
]


@dataclass
class DatasetInspection:
    """Summary statistics from inspecting raw dataset files."""

    files_loaded: int
    total_rows: int
    total_columns: int
    columns: List[str]
    duplicate_rows: int
    missing_cells: int
    raw_label_counts: Dict[str, int]
    mapped_category_counts: Dict[str, int]
    unmapped_labels: List[str]


def map_raw_label_to_category(raw_label: str) -> Optional[str]:
    """Map a raw CICIoT2023 label string to one of the 8 canonical categories."""
    return map_original_label(raw_label)


def download_ciciot2023_subset(
    target_dir: Optional[Path] = None,
    files: Optional[List[str]] = None,
    repo_id: str = DEFAULT_HF_REPO,
    max_rows_per_file: Optional[int] = None,
) -> List[Path]:
    """Download real CICIoT2023 CSV files from HuggingFace into data/raw/CICIoT2023/CSV/."""
    settings = get_settings()
    out_dir = target_dir or (settings.raw_data_dir / "CICIoT2023" / "CSV")
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_files = files or DEFAULT_SUBSET_FILES

    # Check if optional extra files exist; if any specific file fails, log and continue
    downloaded: List[Path] = []
    for rel_path in selected_files:
        filename = Path(rel_path).name
        dest_path = out_dir / filename
        if dest_path.exists() and dest_path.stat().st_size > 0:
            downloaded.append(dest_path)
            continue

        logger.info("Downloading %s from %s...", rel_path, repo_id)
        try:
            cached_path = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=rel_path,
                    repo_type="dataset",
                )
            )
            if max_rows_per_file is not None:
                df_part = pd.read_csv(cached_path, nrows=max_rows_per_file, low_memory=False)
                df_part.to_csv(dest_path, index=False)
            else:
                dest_path.write_bytes(cached_path.read_bytes())
            downloaded.append(dest_path)
        except Exception as exc:
            logger.warning("Could not download %s: %s", rel_path, exc)
    return downloaded


def list_available_hf_files(repo_id: str = DEFAULT_HF_REPO) -> List[str]:
    """List CSV files available in the HuggingFace CICIoT2023 repository."""
    api = HfApi()
    entries = api.list_repo_tree(repo_id, path_in_repo="CSVS", repo_type="dataset", recursive=True)
    return [e.path for e in entries if getattr(e, "path", "").endswith(".csv")]


def _detect_raw_label_series(df: pd.DataFrame, source_file: str) -> pd.Series:
    """Extract raw label column from CICFlowMeter CSV or fallback to filename prefix."""
    return extract_original_label_series(df, source_file)


def load_raw_csv_files(
    data_dir: Optional[Path] = None,
    max_rows_per_file: Optional[int] = 25000,
) -> pd.DataFrame:
    """Load CSV files from data/raw/CICIoT2023/CSV/ (recursively) and attach provenance columns."""
    settings = get_settings()
    csv_files = discover_csv_files(data_dir)
    if not csv_files:
        target = data_dir or (settings.raw_data_dir / "CICIoT2023" / "CSV")
        raise FileNotFoundError(
            f"No CSV files found in {target}. Place CICIoT2023 CSVs there or run download_ciciot2023_subset()."
        )

    frames: List[pd.DataFrame] = []
    for path in csv_files:
        try:
            df = pd.read_csv(path, nrows=max_rows_per_file, low_memory=False)
        except Exception as exc:
            logger.warning("Skipping unreadable CSV %s: %s", path.name, exc)
            continue
        if df.empty:
            continue
        df.columns = [str(c).strip() for c in df.columns]
        raw_labels = _detect_raw_label_series(df, path.name)
        df["original_label"] = raw_labels
        df["attack_category"] = raw_labels.map(map_original_label)
        df["raw_label"] = df["original_label"]
        df["target_category"] = df["attack_category"]
        df["source_session"] = path.name
        frames.append(df)

    if not frames:
        raise ValueError("Loaded 0 non-empty CSV files.")

    combined = pd.concat(frames, ignore_index=True)
    logger.info("Loaded %d rows across %d files", len(combined), len(frames))
    return combined


def inspect_dataframe(df: pd.DataFrame, files_loaded: int = 1) -> DatasetInspection:
    """Inspect columns, missing values, duplicates, and label mapping coverage."""
    feature_cols = [
        c for c in df.columns if c not in {"raw_label", "target_category", "source_session"}
    ]
    dup_count = int(df.duplicated(subset=feature_cols).sum()) if feature_cols else 0
    missing_cells = int(df[feature_cols].isna().sum().sum()) if feature_cols else 0

    raw_counts = (
        df["raw_label"].value_counts().to_dict() if "raw_label" in df.columns else {}
    )
    mapped_counts = (
        df["target_category"].fillna("UNMAPPED").value_counts().to_dict()
        if "target_category" in df.columns
        else {}
    )
    unmapped = sorted(
        {str(u) for u in df.loc[df["target_category"].isna(), "raw_label"].tolist()}
    ) if "target_category" in df.columns else []

    return DatasetInspection(
        files_loaded=files_loaded,
        total_rows=len(df),
        total_columns=len(df.columns),
        columns=list(df.columns),
        duplicate_rows=dup_count,
        missing_cells=missing_cells,
        raw_label_counts={str(k): int(v) for k, v in raw_counts.items()},
        mapped_category_counts={
            str(k): int(v)
            for k, v in mapped_counts.items()
            if k in ATTACK_CATEGORIES or k == "UNMAPPED"
        },
        unmapped_labels=[str(u) for u in unmapped],
    )


def load_and_inspect(
    data_dir: Optional[Path] = None,
    max_rows_per_file: Optional[int] = 25000,
) -> Tuple[pd.DataFrame, DatasetInspection]:
    """Load raw CICIoT2023 CSV files and return both the DataFrame and inspection report."""
    df = load_raw_csv_files(data_dir=data_dir, max_rows_per_file=max_rows_per_file)
    files_loaded = int(df["source_session"].nunique()) if "source_session" in df.columns else 1
    return df, inspect_dataframe(df, files_loaded=files_loaded)
