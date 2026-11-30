"""Memory-efficient, chunk-based dataset inspection for raw CICIoT2023 CSV files."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd

from config.settings import get_settings
from src import get_logger
from src.data.label_mapper import extract_original_label_series, map_original_label

logger = get_logger(__name__)


def discover_csv_files(raw_dir: Optional[Path] = None) -> List[Path]:
    """Recursively discover CSV files in data/raw/CICIoT2023/CSV/ (with fallback)."""
    settings = get_settings()
    if raw_dir is not None:
        search_root = raw_dir
    else:
        preferred = settings.raw_data_dir / "CICIoT2023" / "CSV"
        search_root = preferred if preferred.exists() else settings.raw_data_dir

    files = sorted(p for p in search_root.rglob("*.csv") if p.is_file())
    if not files and raw_dir is None and search_root != settings.raw_data_dir:
        files = sorted(p for p in settings.raw_data_dir.rglob("*.csv") if p.is_file())
    return files


class _RunningStats:
    """Welford online accumulator for streaming numeric statistics across chunks."""

    def __init__(self) -> None:
        self.count: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0
        self.min_val: float = math.inf
        self.max_val: float = -math.inf

    def update_array(self, values: np.ndarray) -> None:
        finite = values[np.isfinite(values)]
        if len(finite) == 0:
            return
        n_b = len(finite)
        mean_b = float(np.mean(finite))
        m2_b = float(np.sum((finite - mean_b) ** 2))
        min_b = float(np.min(finite))
        max_b = float(np.max(finite))

        if self.count == 0:
            self.count = n_b
            self.mean = mean_b
            self.m2 = m2_b
            self.min_val = min_b
            self.max_val = max_b
            return

        total = self.count + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / total)
        self.m2 = self.m2 + m2_b + (delta ** 2) * (self.count * n_b / total)
        self.count = total
        self.min_val = min(self.min_val, min_b)
        self.max_val = max(self.max_val, max_b)

    def to_dict(self) -> Dict[str, Any]:
        if self.count == 0:
            return {"count": 0, "min": None, "max": None, "mean": None, "std": None}
        var = self.m2 / max(self.count - 1, 1)
        return {
            "count": int(self.count),
            "min": round(self.min_val, 6),
            "max": round(self.max_val, 6),
            "mean": round(self.mean, 6),
            "std": round(math.sqrt(max(var, 0.0)), 6),
        }


def inspect_ciciot_dataset(
    raw_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    chunksize: int = 25_000,
) -> Dict[str, Any]:
    """Inspect all discovered raw CICIoT2023 CSV files via chunked streaming.

    Generates:
      - ``dataset_profile.json``
      - ``class_distribution.csv``
      - ``dataset_inspection_report.txt``
    """
    settings = get_settings()
    out_dir = output_dir or settings.processed_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_files = discover_csv_files(raw_dir)
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found under {raw_dir or (settings.raw_data_dir / 'CICIoT2023' / 'CSV')}."
        )

    file_inventory: List[Dict[str, Any]] = []
    column_sets: Dict[str, List[str]] = {}
    dtype_map: Dict[str, str] = {}
    sample_records: List[Dict[str, Any]] = []

    total_rows = 0
    missing_counts: Counter[str] = Counter()
    inf_counts: Counter[str] = Counter()
    original_label_counts: Counter[str] = Counter()
    mapped_category_counts: Counter[str] = Counter()
    running_stats: Dict[str, _RunningStats] = {}
    seen_hashes: Set[int] = set()
    duplicate_rows_est = 0
    errors: List[str] = []

    logger.info("Inspecting %d CSV files using chunksize=%d...", len(csv_files), chunksize)
    for idx, path in enumerate(csv_files, start=1):
        size_mb = round(path.stat().st_size / (1024 * 1024), 3)
        file_rows = 0
        try:
            reader = pd.read_csv(path, chunksize=chunksize, low_memory=False)
            for chunk_i, chunk in enumerate(reader):
                chunk.columns = [str(c).strip() for c in chunk.columns]
                if chunk_i == 0:
                    column_sets[path.name] = list(chunk.columns)
                    for col, dt in chunk.dtypes.items():
                        dtype_map.setdefault(col, str(dt))
                    if len(sample_records) < 5:
                        sample_records.append(
                            {
                                "source_file": path.name,
                                "row": {k: str(v) for k, v in chunk.iloc[0].to_dict().items()},
                            }
                        )

                file_rows += len(chunk)
                total_rows += len(chunk)

                # Missing values per column
                na_series = chunk.isna().sum()
                for col, cnt in na_series.items():
                    if cnt > 0:
                        missing_counts[col] += int(cnt)

                # Numeric statistics and infinity detection
                for col in chunk.columns:
                    if col in {"Flow ID", "Src IP", "Dst IP", "Timestamp", "Label", "Category", "Attack Name"}:
                        continue
                    numeric_vals = pd.to_numeric(chunk[col], errors="coerce").to_numpy(dtype=np.float64)
                    # Only treat column as numeric if any finite or inf values were parsed from non-null entries
                    if np.any(np.isfinite(numeric_vals)) or np.any(np.isinf(numeric_vals)):
                        inf_n = int(np.isinf(numeric_vals).sum())
                        if inf_n > 0:
                            inf_counts[col] += inf_n
                        if col not in running_stats:
                            running_stats[col] = _RunningStats()
                        running_stats[col].update_array(numeric_vals)

                # Chunk-based exact row hash duplicate analysis
                row_hashes = pd.util.hash_pandas_object(chunk, index=False).tolist()
                for h in row_hashes:
                    if h in seen_hashes:
                        duplicate_rows_est += 1
                    else:
                        seen_hashes.add(h)

                # Target label extraction and canonical category counts
                orig_labels = extract_original_label_series(chunk, path.name)
                for lbl, cnt in orig_labels.value_counts().items():
                    original_label_counts[str(lbl)] += int(cnt)
                    mapped = map_original_label(lbl) or "UNMAPPED"
                    mapped_category_counts[mapped] += int(cnt)

            logger.info("[%d/%d] Inspected %s (%d rows)", idx, len(csv_files), path.name, file_rows)
        except Exception as exc:
            err_msg = f"{path.name}: {exc}"
            logger.error("Failed inspecting %s", err_msg)
            errors.append(err_msg)

        file_inventory.append(
            {"file_name": path.name, "path": str(path), "size_mb": size_mb, "rows": file_rows}
        )

    all_col_lists = list(column_sets.values())
    common_cols = sorted(set.intersection(*(set(c) for c in all_col_lists))) if all_col_lists else []
    union_cols = sorted(set.union(*(set(c) for c in all_col_lists))) if all_col_lists else []
    schema_consistent = len({tuple(c) for c in all_col_lists}) <= 1

    numeric_stats = {col: acc.to_dict() for col, acc in sorted(running_stats.items())}

    profile: Dict[str, Any] = {
        "dataset_root": str(csv_files[0].parent),
        "file_count": len(csv_files),
        "total_rows": int(total_rows),
        "total_size_mb": round(sum(f["size_mb"] for f in file_inventory), 3),
        "schema_consistent_across_files": schema_consistent,
        "common_column_count": len(common_cols),
        "union_column_count": len(union_cols),
        "columns": union_cols,
        "dtypes": dtype_map,
        "duplicate_rows_detected": int(duplicate_rows_est),
        "total_missing_cells": int(sum(missing_counts.values())),
        "missing_values_by_column": dict(missing_counts),
        "total_infinite_cells": int(sum(inf_counts.values())),
        "infinite_values_by_column": dict(inf_counts),
        "unique_original_labels": len(original_label_counts),
        "original_label_distribution": dict(original_label_counts.most_common()),
        "attack_category_distribution": dict(mapped_category_counts.most_common()),
        "numeric_feature_statistics": numeric_stats,
        "files": file_inventory,
        "sample_records": sample_records[:3],
        "errors": errors,
    }

    profile_path = out_dir / "dataset_profile.json"
    profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    # Save class_distribution.csv
    dist_rows = []
    for orig_lbl, cnt in original_label_counts.most_common():
        dist_rows.append(
            {
                "original_label": orig_lbl,
                "attack_category": map_original_label(orig_lbl) or "UNMAPPED",
                "row_count": cnt,
                "percentage": round((cnt / max(total_rows, 1)) * 100.0, 4),
            }
        )
    dist_df = pd.DataFrame(dist_rows)
    dist_path = out_dir / "class_distribution.csv"
    dist_df.to_csv(dist_path, index=False)

    # Save human-readable dataset_inspection_report.txt
    lines = [
        "IoT Sentinel AI — CICIoT2023 Dataset Inspection Report",
        "=" * 60,
        f"Discovered CSV files   : {profile['file_count']}",
        f"Total dataset size     : {profile['total_size_mb']} MB",
        f"Total raw rows         : {profile['total_rows']:,}",
        f"Columns (union/common) : {profile['union_column_count']} / {profile['common_column_count']}",
        f"Schema identical?      : {profile['schema_consistent_across_files']}",
        f"Exact duplicate rows   : {profile['duplicate_rows_detected']:,}",
        f"Missing cells          : {profile['total_missing_cells']:,}",
        f"Infinite (+/-inf) cells: {profile['total_infinite_cells']:,}",
        f"Unique original labels : {profile['unique_original_labels']}",
        "",
        "Attack Category Distribution (8 Canonical Classes):",
    ]
    for cat, cnt in profile["attack_category_distribution"].items():
        pct = (cnt / max(total_rows, 1)) * 100.0
        lines.append(f"  - {cat:<16s}: {cnt:>8,} ({pct:5.2f}%)")
    lines.append("")
    lines.append("Original Attack Labels:")
    for lbl, cnt in profile["original_label_distribution"].items():
        lines.append(f"  - {lbl:<28s}: {cnt:>8,}")
    if missing_counts:
        lines.append("")
        lines.append("Columns with Missing Values:")
        for col, cnt in missing_counts.most_common():
            lines.append(f"  - {col}: {cnt:,}")
    if inf_counts:
        lines.append("")
        lines.append("Columns with Infinite Values:")
        for col, cnt in inf_counts.most_common():
            lines.append(f"  - {col}: {cnt:,}")

    txt_path = out_dir / "dataset_inspection_report.txt"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return profile


if __name__ == "__main__":
    summary = inspect_ciciot_dataset()
    print(
        f"Inspected {summary['file_count']} files, {summary['total_rows']:,} rows, "
        f"{summary['unique_original_labels']} original labels."
    )
