"""Controlled CSV replay manager for Dataset Simulation Mode."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from config.settings import get_settings


def list_sample_csvs() -> List[Path]:
    """List available replay CSV files in data/samples/."""
    settings = get_settings()
    settings.ensure_directories()
    return sorted(settings.sample_data_dir.glob("*.csv"))


def normalize_uploaded_csv(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate and normalize an uploaded CICIoT2023/CICFlowMeter CSV DataFrame for inference."""
    if df is None or df.empty:
        raise ValueError("Uploaded CSV contains zero traffic flow records.")

    clean_df = df.copy()
    clean_df.columns = [str(c).strip() for c in clean_df.columns]

    flow_feature_markers = {
        "Flow Duration",
        "Flow Packets/s",
        "Flow Bytes/s",
        "Total Fwd Packet",
        "Average Packet Size",
        "Protocol",
    }
    if not (set(clean_df.columns) & flow_feature_markers):
        raise ValueError(
            "Uploaded CSV does not contain expected CICIoT2023 / CICFlowMeter flow columns "
            "(e.g., Flow Duration, Flow Packets/s, Protocol, Total Fwd Packet)."
        )

    defaults = {
        "Src IP": "192.168.1.100",
        "Dst IP": "10.0.0.1",
        "Src Port": 0,
        "Dst Port": 0,
        "Protocol": 6,
    }
    filled: List[str] = []
    for col, fallback in defaults.items():
        if col not in clean_df.columns:
            clean_df[col] = fallback
            filled.append(col)

    return clean_df.reset_index(drop=True), {
        "rows": int(len(clean_df)),
        "columns": int(len(clean_df.columns)),
        "filled_defaults": filled,
    }


def load_replay_batch(
    csv_path: Path,
    offset: int = 0,
    batch_size: int = 25,
) -> tuple[pd.DataFrame, int]:
    """Read a deterministic slice of rows from a replay CSV file.

    Returns (batch_dataframe, total_rows_in_file).
    """
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    total = len(df)
    if total == 0:
        return df, 0
    start = offset % total
    end = min(start + batch_size, total)
    batch = df.iloc[start:end].copy().reset_index(drop=True)
    return batch, total
