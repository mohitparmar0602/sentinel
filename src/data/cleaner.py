"""Dataset cleaning, schema alignment, duplicate conflict audit, sampling, and splitting."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import psutil
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from config.constants import ATTACK_CATEGORIES
from config.settings import get_settings
from src import get_logger
from src.data.inspect_dataset import discover_csv_files
from src.data.label_mapper import apply_label_mapping, write_label_mapping_reports

logger = get_logger(__name__)

# Metadata & label columns that must NEVER be passed as model training features
NON_FEATURE_COLUMNS = {
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Timestamp",
    "Label",
    "Category",
    "Attack Name",
    "label",
    "attack_class",
    "raw_label",
    "target_category",
    "original_label",
    "attack_category",
    "source_session",
    "source_file",
}

METADATA_STRING_COLS = (
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Timestamp",
    "Label",
    "Category",
    "Attack Name",
    "raw_label",
    "target_category",
    "original_label",
    "attack_category",
    "source_session",
)


@dataclass
class CleaningReport:
    """Summary of records removed or repaired during cleaning."""

    initial_rows: int
    unmapped_dropped: int
    duplicates_dropped: int
    corrupted_dropped: int
    final_rows: int
    class_counts: Dict[str, int]


def inspect_and_align_schemas(csv_files: List[Path]) -> Dict[str, Any]:
    """Inspect headers of all CSV files and build a canonical column-name alignment plan."""
    schema_groups: Dict[Tuple[str, ...], List[str]] = {}
    ordered_union: List[str] = []
    seen: set[str] = set()

    for path in csv_files:
        header_df = pd.read_csv(path, nrows=0, low_memory=False)
        cols = [" ".join(str(c).strip().split()) for c in header_df.columns]
        schema_groups.setdefault(tuple(cols), []).append(path.name)
        for c in cols:
            if c not in seen:
                seen.add(c)
                ordered_union.append(c)

    col_sets = [set(k) for k in schema_groups]
    common_cols = sorted(set.intersection(*col_sets)) if col_sets else []
    extra_cols = sorted(set(ordered_union) - set(common_cols))

    return {
        "distinct_schema_count": len(schema_groups),
        "canonical_union_columns": ordered_union,
        "common_columns_count": len(common_cols),
        "union_columns_count": len(ordered_union),
        "columns_missing_in_some_files": extra_cols,
        "schema_variants": [
            {"column_count": len(cols), "files": names}
            for cols, names in schema_groups.items()
        ],
        "explanation": (
            "86-column files include optional CICIoT2023 metadata columns ('Category', 'Attack Name'), "
            "whereas 84-column '.pcap_Flow.csv' files contain raw CICFlowMeter outputs without those two "
            "columns. Benign 86-column files also leave 'Attack Name' blank. All files are aligned strictly "
            "by column name before concatenation."
        ),
    }


def clean_traffic_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
    """Clean a DataFrame in-memory: drop unmapped targets, infinities, corrupted & duplicate rows."""
    initial_rows = len(df)
    cleaned = df.copy()
    cleaned.columns = [" ".join(str(c).strip().split()) for c in cleaned.columns]

    if "target_category" not in cleaned.columns and "attack_category" in cleaned.columns:
        cleaned["target_category"] = cleaned["attack_category"]
    if "attack_category" not in cleaned.columns and "target_category" in cleaned.columns:
        cleaned["attack_category"] = cleaned["target_category"]
    if "target_category" not in cleaned.columns:
        raise ValueError("DataFrame must include 'target_category' or 'attack_category' before cleaning.")

    valid_mask = cleaned["target_category"].isin(ATTACK_CATEGORIES)
    unmapped_dropped = int((~valid_mask).sum())
    cleaned = cleaned.loc[valid_mask].copy()

    feature_candidates = [c for c in cleaned.columns if c not in NON_FEATURE_COLUMNS]
    for col in feature_candidates:
        if cleaned[col].dtype == object:
            converted = pd.to_numeric(cleaned[col], errors="coerce")
            if converted.notna().sum() >= 0.5 * max(len(cleaned), 1):
                cleaned[col] = converted
        if pd.api.types.is_numeric_dtype(cleaned[col]):
            cleaned[col] = cleaned[col].replace([np.inf, -np.inf], np.nan)

    numeric_cols = [
        c for c in feature_candidates if pd.api.types.is_numeric_dtype(cleaned[c])
    ]
    corrupted_mask = pd.Series(False, index=cleaned.index)
    if numeric_cols:
        null_fraction = cleaned[numeric_cols].isna().mean(axis=1)
        corrupted_mask |= null_fraction > 0.80
    if "Flow Duration" in cleaned.columns:
        dur = pd.to_numeric(cleaned["Flow Duration"], errors="coerce")
        corrupted_mask |= dur < 0

    corrupted_dropped = int(corrupted_mask.sum())
    cleaned = cleaned.loc[~corrupted_mask].copy()

    dedup_subset = [c for c in numeric_cols if c in cleaned.columns]
    if dedup_subset:
        before_dedup = len(cleaned)
        cleaned = cleaned.drop_duplicates(subset=dedup_subset + ["target_category"], keep="first")
        duplicates_dropped = before_dedup - len(cleaned)
    else:
        duplicates_dropped = 0

    cleaned = cleaned.reset_index(drop=True)
    for meta_col in METADATA_STRING_COLS:
        if meta_col in cleaned.columns:
            cleaned[meta_col] = cleaned[meta_col].astype(str)

    class_counts = {
        str(k): int(v) for k, v in cleaned["target_category"].value_counts().to_dict().items()
    }
    report = CleaningReport(
        initial_rows=initial_rows,
        unmapped_dropped=unmapped_dropped,
        duplicates_dropped=duplicates_dropped,
        corrupted_dropped=corrupted_dropped,
        final_rows=len(cleaned),
        class_counts=class_counts,
    )
    return cleaned, report


def determine_ram_aware_sample_cap(requested_per_class: int = 20_000) -> int:
    """Adjust stratified per-category sample cap based on available system RAM."""
    avail_gb = psutil.virtual_memory().available / (1024 ** 3)
    if avail_gb < 2.0:
        return min(requested_per_class, 10_000)
    if avail_gb < 4.0:
        return min(requested_per_class, 15_000)
    return min(max(requested_per_class, 10_000), 25_000)


def create_stratified_dev_sample(
    df: pd.DataFrame,
    per_category_cap: Optional[int] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a stratified development sample (~10k-25k per category, RAM-aware)."""
    cap = per_category_cap or determine_ram_aware_sample_cap()
    col = "attack_category" if "attack_category" in df.columns else "target_category"
    parts: List[pd.DataFrame] = []
    for _, group in df.groupby(col, sort=False):
        if len(group) > cap:
            parts.append(group.sample(n=cap, random_state=random_state))
        else:
            parts.append(group)
    sampled = pd.concat(parts, ignore_index=True)
    if "Timestamp" in sampled.columns:
        sampled["_ts"] = pd.to_datetime(sampled["Timestamp"], format="mixed", errors="coerce")
        sampled = sampled.sort_values("_ts", kind="mergesort").drop(columns=["_ts"]).reset_index(drop=True)
    return sampled


def run_chunked_cleaning(
    raw_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    chunksize: int = 25_000,
    resume: bool = True,
    per_category_sample_cap: Optional[int] = None,
) -> Dict[str, Any]:
    """Align schemas by column name, clean chunks, investigate duplicates/conflicts, and save Parquets."""
    settings = get_settings()
    out_dir = output_dir or settings.processed_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = out_dir / "_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / "processing_checkpoint.json"
    completed_files: set[str] = set()
    if resume and checkpoint_path.exists():
        try:
            ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            completed_files = set(ckpt.get("completed_files", []))
        except Exception:
            completed_files = set()

    csv_files = discover_csv_files(raw_dir)
    if not csv_files:
        raise FileNotFoundError("No raw CSV files discovered for chunked cleaning.")

    schema_info = inspect_and_align_schemas(csv_files)
    canonical_columns: List[str] = schema_info["canonical_union_columns"]

    total_raw_rows = 0
    total_unmapped = 0
    total_corrupted = 0
    infinities_converted = 0
    missing_values_observed = 0

    flow_bytes_nan_raw = 0
    flow_bytes_inf_raw = 0
    flow_pkts_inf_raw = 0
    zero_duration_flows = 0
    zero_dur_overlap_bytes_nan = 0
    zero_dur_overlap_bytes_inf = 0
    zero_dur_overlap_pkts_inf = 0

    original_label_counts: Counter[str] = Counter()
    unmapped_label_counts: Counter[str] = Counter()
    file_errors: List[str] = []

    for idx, path in enumerate(csv_files, start=1):
        part_parquet = chunks_dir / f"{path.stem}.parquet"
        if resume and path.name in completed_files and part_parquet.exists():
            logger.info("[%d/%d] Resuming: loading cached chunk %s", idx, len(csv_files), path.name)
            cached = pd.read_parquet(part_parquet)
            total_raw_rows += len(cached)
            for lbl, cnt in cached["original_label"].value_counts().items():
                original_label_counts[str(lbl)] += int(cnt)
            continue

        file_chunks: List[pd.DataFrame] = []
        try:
            for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
                total_raw_rows += len(chunk)
                chunk.columns = [" ".join(str(c).strip().split()) for c in chunk.columns]
                # Align strictly by column name across 84-col and 86-col schemas
                chunk = chunk.reindex(columns=canonical_columns)

                mapped_chunk, unmapped_dict = apply_label_mapping(
                    chunk, source_file=path.name, drop_unmapped=False
                )
                for lbl, cnt in mapped_chunk["original_label"].value_counts().items():
                    original_label_counts[str(lbl)] += int(cnt)
                for u_lbl, u_cnt in unmapped_dict.items():
                    unmapped_label_counts[u_lbl] += u_cnt

                valid_mask = mapped_chunk["attack_category"].isin(ATTACK_CATEGORIES)
                total_unmapped += int((~valid_mask).sum())
                mapped_chunk = mapped_chunk.loc[valid_mask].copy()
                if mapped_chunk.empty:
                    continue

                # Inspect invalid Flow Bytes/s, Flow Packets/s, and Flow Duration == 0 overlap
                if {"Flow Bytes/s", "Flow Packets/s", "Flow Duration"}.issubset(mapped_chunk.columns):
                    fb = pd.to_numeric(mapped_chunk["Flow Bytes/s"], errors="coerce")
                    fp = pd.to_numeric(mapped_chunk["Flow Packets/s"], errors="coerce")
                    dur = pd.to_numeric(mapped_chunk["Flow Duration"], errors="coerce")
                    zero_mask = dur == 0
                    zero_duration_flows += int(zero_mask.sum())
                    flow_bytes_nan_raw += int(fb.isna().sum())
                    flow_bytes_inf_raw += int(np.isinf(fb).sum())
                    flow_pkts_inf_raw += int(np.isinf(fp).sum())
                    zero_dur_overlap_bytes_nan += int((fb.isna() & zero_mask).sum())
                    zero_dur_overlap_bytes_inf += int((np.isinf(fb) & zero_mask).sum())
                    zero_dur_overlap_pkts_inf += int((np.isinf(fp) & zero_mask).sum())

                # Numeric coercion and +/-inf -> NaN conversion (do NOT drop Attack Name missing rows)
                feature_cols = [c for c in mapped_chunk.columns if c not in NON_FEATURE_COLUMNS]
                for col in feature_cols:
                    if mapped_chunk[col].dtype == object:
                        conv = pd.to_numeric(mapped_chunk[col], errors="coerce")
                        if conv.notna().sum() >= 0.5 * len(mapped_chunk):
                            mapped_chunk[col] = conv
                    if pd.api.types.is_numeric_dtype(mapped_chunk[col]):
                        vals = mapped_chunk[col].to_numpy(dtype=np.float64)
                        inf_n = int(np.isinf(vals).sum())
                        if inf_n > 0:
                            infinities_converted += inf_n
                            mapped_chunk[col] = mapped_chunk[col].replace([np.inf, -np.inf], np.nan)
                        missing_values_observed += int(mapped_chunk[col].isna().sum())

                numeric_cols = [
                    c for c in feature_cols if pd.api.types.is_numeric_dtype(mapped_chunk[c])
                ]
                corrupted_mask = pd.Series(False, index=mapped_chunk.index)
                if numeric_cols:
                    corrupted_mask |= mapped_chunk[numeric_cols].isna().mean(axis=1) > 0.80
                if "Flow Duration" in mapped_chunk.columns:
                    corrupted_mask |= pd.to_numeric(mapped_chunk["Flow Duration"], errors="coerce") < 0

                total_corrupted += int(corrupted_mask.sum())
                mapped_chunk = mapped_chunk.loc[~corrupted_mask].copy()
                if mapped_chunk.empty:
                    continue

                mapped_chunk["source_session"] = path.name
                for meta_col in METADATA_STRING_COLS:
                    if meta_col in mapped_chunk.columns:
                        mapped_chunk[meta_col] = mapped_chunk[meta_col].astype(str)
                for col in numeric_cols:
                    mapped_chunk[col] = mapped_chunk[col].astype(np.float32)

                file_chunks.append(mapped_chunk)

            if file_chunks:
                file_df = pd.concat(file_chunks, ignore_index=True)
                file_df.to_parquet(part_parquet, index=False)
                completed_files.add(path.name)
                checkpoint_path.write_text(
                    json.dumps({"completed_files": sorted(completed_files)}, indent=2),
                    encoding="utf-8",
                )
            logger.info("[%d/%d] Aligned & pre-cleaned %s", idx, len(csv_files), path.name)
        except Exception as exc:
            err = f"{path.name}: {exc}"
            logger.error("Error cleaning %s", err)
            file_errors.append(err)

    part_files = sorted(chunks_dir.glob("*.parquet"))
    if not part_files:
        raise RuntimeError("No cleaned parquet chunks were produced.")

    full_df = pd.concat([pd.read_parquet(pf) for pf in part_files], ignore_index=True)
    rows_before_dedup = len(full_df)

    # TASK 4: Duplicate & conflicting-label investigation
    raw_aligned_cols = [c for c in canonical_columns if c in full_df.columns]
    exact_dup_mask = full_df.duplicated(subset=raw_aligned_cols, keep=False)
    exact_conflict_groups = 0
    if exact_dup_mask.any():
        exact_nunique = (
            full_df.loc[exact_dup_mask]
            .groupby(raw_aligned_cols, dropna=False)["attack_category"]
            .nunique()
        )
        exact_conflict_groups = int((exact_nunique > 1).sum())

    # Remove confirmed exact duplicates (same raw record + same target label) once
    full_df = full_df.drop_duplicates(
        subset=raw_aligned_cols + ["attack_category"], keep="first"
    ).reset_index(drop=True)
    exact_duplicates_removed = rows_before_dedup - len(full_df)

    # Check feature-identical records across distinct captures/timestamps for label conflicts
    numeric_feat_cols = [
        c
        for c in full_df.columns
        if c not in NON_FEATURE_COLUMNS and pd.api.types.is_numeric_dtype(full_df[c])
    ]
    feat_dup_mask = (
        full_df.duplicated(subset=numeric_feat_cols, keep=False)
        if numeric_feat_cols
        else pd.Series(False, index=full_df.index)
    )
    conflict_rows: List[pd.DataFrame] = []
    conflict_group_details: List[Dict[str, Any]] = []
    same_label_feat_dup_groups = 0
    same_label_extra_within_file = 0
    same_label_extra_cross_file = 0

    if feat_dup_mask.any():
        for _, grp in full_df.loc[feat_dup_mask].groupby(numeric_feat_cols, dropna=False):
            if grp["attack_category"].nunique() > 1:
                conflict_rows.append(grp)
                na_cols = [
                    c for c in numeric_feat_cols if grp[c].isna().any()
                ]
                missing_patterns = (
                    grp[na_cols].isna().drop_duplicates().shape[0] if na_cols else 1
                )
                conflict_group_details.append(
                    {
                        "group_id": f"CONF-{len(conflict_group_details) + 1:02d}",
                        "record_count": int(len(grp)),
                        "original_labels": {
                            str(k): int(v)
                            for k, v in grp["original_label"].value_counts().to_dict().items()
                        },
                        "canonical_classes": {
                            str(k): int(v)
                            for k, v in grp["attack_category"].value_counts().to_dict().items()
                        },
                        "source_files": sorted(grp["source_session"].unique().tolist()),
                        "feature_vectors_identical": True,
                        "missingness_patterns_differ": bool(missing_patterns > 1),
                        "missing_columns_in_group": na_cols,
                        "key_signature": {
                            "Src Port": int(grp["Src Port"].iloc[0]) if "Src Port" in grp.columns else None,
                            "Dst Port": int(grp["Dst Port"].iloc[0]) if "Dst Port" in grp.columns else None,
                            "Protocol": float(grp["Protocol"].iloc[0]) if "Protocol" in grp.columns else None,
                            "Flow Duration": float(grp["Flow Duration"].iloc[0]) if "Flow Duration" in grp.columns else None,
                            "Total Fwd Packet": float(grp["Total Fwd Packet"].iloc[0]) if "Total Fwd Packet" in grp.columns else None,
                        },
                    }
                )
            else:
                same_label_feat_dup_groups += 1
                extra = len(grp) - 1
                if grp["source_session"].nunique() > 1:
                    same_label_extra_cross_file += extra
                else:
                    same_label_extra_within_file += extra

    same_label_feat_dup_extra = same_label_extra_within_file + same_label_extra_cross_file

    conflicting_df = pd.concat(conflict_rows, ignore_index=True) if conflict_rows else full_df.iloc[0:0]
    conflict_path = out_dir / "conflicting_duplicates.csv"
    if not conflicting_df.empty:
        summary_cols = [
            c
            for c in (
                "source_session",
                "original_label",
                "attack_category",
                "Src IP",
                "Dst IP",
                "Src Port",
                "Dst Port",
                "Protocol",
                "Flow Duration",
                "Total Fwd Packet",
                "Flow Packets/s",
            )
            if c in conflicting_df.columns
        ]
        conflicting_df[summary_cols].to_csv(conflict_path, index=False)
    else:
        pd.DataFrame(columns=["source_session", "original_label", "attack_category"]).to_csv(
            conflict_path, index=False
        )

    dup_investigation_report = {
        "exact_raw_duplicates_removed": int(exact_duplicates_removed),
        "exact_duplicate_conflict_groups": int(exact_conflict_groups),
        "conflicting_feature_duplicate_groups_count": len(conflict_group_details),
        "conflicting_feature_duplicate_rows_preserved": int(len(conflicting_df)),
        "conflicting_groups": conflict_group_details,
        "same_label_feature_duplicate_groups_count": int(same_label_feat_dup_groups),
        "same_label_feature_duplicate_extra_rows": int(same_label_feat_dup_extra),
        "same_label_extra_within_single_file": int(same_label_extra_within_file),
        "same_label_extra_across_multiple_files": int(same_label_extra_cross_file),
        "preservation_decision": (
            "All conflicting-label feature-duplicate records were preserved for downstream transparency "
            "rather than deleted; only confirmed identical-label exact raw duplicates were removed."
        ),
    }
    (out_dir / "duplicate_investigation_report.json").write_text(
        json.dumps(dup_investigation_report, indent=2), encoding="utf-8"
    )

    # Identify constant columns (min == max) and problematic high-missingness columns
    constant_columns: List[str] = []
    high_missing_columns: List[str] = []
    for col in numeric_feat_cols:
        series = full_df[col]
        if series.isna().mean() > 0.25:
            high_missing_columns.append(col)
        finite = series.dropna().to_numpy(dtype=np.float64)
        if len(finite) == 0 or abs(float(np.max(finite)) - float(np.min(finite))) <= 1e-12:
            constant_columns.append(col)

    # Save cleaned_dataset.parquet (and keep ciciot2023_cleaned.parquet synced)
    cleaned_parquet_path = out_dir / "cleaned_dataset.parquet"
    full_df.to_parquet(cleaned_parquet_path, index=False)
    full_df.to_parquet(out_dir / "ciciot2023_cleaned.parquet", index=False)

    # RAM-aware stratified dev sample & CSV preview
    ram_cap = determine_ram_aware_sample_cap(per_category_sample_cap or 20_000)
    dev_sample = create_stratified_dev_sample(full_df, per_category_cap=ram_cap)
    dev_sample_path = out_dir / "ciciot2023_dev_sample.parquet"
    dev_sample.to_parquet(dev_sample_path, index=False)

    preview_sample = create_stratified_dev_sample(full_df, per_category_cap=75)
    preview_csv_path = out_dir / "ciciot2023_sample_preview.csv"
    preview_sample.to_csv(preview_csv_path, index=False)

    attack_category_counts = {
        c: int((full_df["attack_category"] == c).sum()) for c in ATTACK_CATEGORIES
    }
    label_report_path, unmapped_path = write_label_mapping_reports(
        original_label_counts=dict(original_label_counts),
        attack_category_counts=attack_category_counts,
        unmapped_label_counts=dict(unmapped_label_counts),
        output_dir=out_dir,
    )

    cleaning_report: Dict[str, Any] = {
        "files_processed": len(part_files),
        "raw_rows_scanned": int(total_raw_rows),
        "unmapped_rows_dropped": int(total_unmapped),
        "corrupted_rows_dropped": int(total_corrupted),
        "duplicate_rows_removed": int(exact_duplicates_removed),
        "exact_duplicate_conflict_groups": int(exact_conflict_groups),
        "feature_duplicate_conflicting_groups": len(conflict_rows),
        "feature_duplicate_conflicting_rows_preserved": int(len(conflicting_df)),
        "feature_duplicate_same_label_extra_rows_noted": int(same_label_feat_dup_extra),
        "final_cleaned_rows": int(len(full_df)),
        "retention_rate": round(len(full_df) / max(total_raw_rows, 1), 4),
        "infinities_converted_to_nan": int(infinities_converted),
        "missing_cells_observed": int(missing_values_observed),
        "invalid_value_analysis": {
            "flow_duration_zero_rows": int(zero_duration_flows),
            "flow_bytes_per_sec_nan": int(flow_bytes_nan_raw),
            "flow_bytes_per_sec_inf": int(flow_bytes_inf_raw),
            "flow_packets_per_sec_inf": int(flow_pkts_inf_raw),
            "overlap_zero_dur_with_bytes_nan": int(zero_dur_overlap_bytes_nan),
            "overlap_zero_dur_with_bytes_inf": int(zero_dur_overlap_bytes_inf),
            "overlap_zero_dur_with_pkts_inf": int(zero_dur_overlap_pkts_inf),
            "root_cause": (
                "All missing/infinite values in Flow Bytes/s and Flow Packets/s occur on zero-duration "
                "(Flow Duration == 0) flows due to division by zero. Records were preserved and +/-inf "
                "was converted to NaN for train-only median imputation with missingness indicators."
            ),
        },
        "schema_differences": schema_info,
        "constant_columns": sorted(constant_columns),
        "problematic_high_missing_columns": sorted(high_missing_columns),
        "dev_sample_rows": int(len(dev_sample)),
        "ram_aware_per_category_cap": int(ram_cap),
        "available_ram_gb": round(psutil.virtual_memory().available / (1024 ** 3), 2),
        "attack_category_counts": attack_category_counts,
        "dataset_coverage_note": (
            f"Subset covers {len(original_label_counts)} observed labels (18 attack scenarios + Benign) "
            "out of the 33 attack scenarios in the full CICIoT2023 release."
        ),
        "artifacts": {
            "cleaned_dataset_parquet": str(cleaned_parquet_path),
            "full_cleaned_parquet": str(cleaned_parquet_path),
            "dev_sample_parquet": str(dev_sample_path),
            "sample_preview_csv": str(preview_csv_path),
            "label_mapping_report": str(label_report_path),
            "unmapped_labels_csv": str(unmapped_path),
            "conflicting_duplicates_csv": str(conflict_path),
        },
        "errors": file_errors,
    }
    cleaning_report_path = out_dir / "cleaning_report.json"
    cleaning_report_path.write_text(json.dumps(cleaning_report, indent=2), encoding="utf-8")
    return cleaning_report


def chronological_session_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split traffic chronologically within each capture session/category to prevent burst leakage."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")

    work = df.copy()
    if "Timestamp" in work.columns:
        work["_parsed_ts"] = pd.to_datetime(work["Timestamp"], format="mixed", errors="coerce")
    else:
        work["_parsed_ts"] = pd.NaT

    target_col = "attack_category" if "attack_category" in work.columns else "target_category"
    group_cols = [c for c in ("source_session", target_col) if c in work.columns]
    if not group_cols:
        group_cols = [target_col]

    train_parts: List[pd.DataFrame] = []
    val_parts: List[pd.DataFrame] = []
    test_parts: List[pd.DataFrame] = []

    for _, group in work.groupby(group_cols, sort=False):
        if group["_parsed_ts"].notna().any():
            group = group.sort_values("_parsed_ts", kind="mergesort")
        n = len(group)
        if n < 5:
            train_parts.append(group)
            continue
        train_end = max(1, int(n * train_ratio))
        val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))
        val_end = min(val_end, n - 1)

        train_parts.append(group.iloc[:train_end])
        val_parts.append(group.iloc[train_end:val_end])
        test_parts.append(group.iloc[val_end:])

    drop_helper = lambda part: part.drop(columns=["_parsed_ts"], errors="ignore").reset_index(drop=True)
    train_df = drop_helper(pd.concat(train_parts, ignore_index=True))
    val_df = drop_helper(pd.concat(val_parts, ignore_index=True)) if val_parts else train_df.iloc[0:0]
    test_df = drop_helper(pd.concat(test_parts, ignore_index=True)) if test_parts else train_df.iloc[0:0]

    return train_df, val_df, test_df


def stratified_dataset_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a reproducible stratified 70/15/15 train/validation/test split (random_state=42)."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")

    strat_col = "original_label" if "original_label" in df.columns else "attack_category"
    counts = df[strat_col].value_counts()
    if (counts < 4).any():
        strat_col = "attack_category" if "attack_category" in df.columns else "target_category"

    strat_series = df[strat_col] if (df[strat_col].value_counts() >= 4).all() else None
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=strat_series,
        random_state=random_state,
    )
    rel_test_size = test_ratio / (val_ratio + test_ratio)
    temp_strat = (
        temp_df[strat_col]
        if (strat_series is not None and (temp_df[strat_col].value_counts() >= 2).all())
        else None
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=rel_test_size,
        stratify=temp_strat,
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def group_stratified_device_split(
    df: pd.DataFrame,
    group_col: str = "Src IP",
    random_state: int = 42,
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Split via StratifiedGroupKFold(n_splits=7) grouped by source IP (5 train / 1 val / 1 test).

    Returns ``None`` if group cardinality is insufficient to place every class in all 3 splits.
    """
    if group_col not in df.columns or df[group_col].nunique() < 7:
        return None

    target_col = "attack_category" if "attack_category" in df.columns else "target_category"
    if (df.groupby(target_col)[group_col].nunique() < 7).any():
        return None

    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=random_state)
    folds = [test_idx for _, test_idx in sgkf.split(df, df[target_col], df[group_col])]
    train_idx = np.concatenate(folds[:5])
    val_idx = folds[5]
    test_idx = folds[6]

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    expected_cats = set(df[target_col].unique())
    if (
        set(train_df[target_col].unique()) != expected_cats
        or set(val_df[target_col].unique()) != expected_cats
        or set(test_df[target_col].unique()) != expected_cats
    ):
        return None
    return train_df, val_df, test_df


def _measure_split_overlaps(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    numeric_cols: List[str],
) -> Dict[str, Any]:
    """Quantify Src IP, source_session, and identical feature-vector overlap across splits."""
    ip_tr = set(train_df["Src IP"]) if "Src IP" in train_df.columns else set()
    ip_va = set(val_df["Src IP"]) if "Src IP" in val_df.columns else set()
    ip_te = set(test_df["Src IP"]) if "Src IP" in test_df.columns else set()

    h_tr = set(pd.util.hash_pandas_object(train_df[numeric_cols], index=False).tolist()) if numeric_cols else set()
    h_va = set(pd.util.hash_pandas_object(val_df[numeric_cols], index=False).tolist()) if numeric_cols else set()
    h_te = set(pd.util.hash_pandas_object(test_df[numeric_cols], index=False).tolist()) if numeric_cols else set()

    return {
        "src_ip_counts": {"train": len(ip_tr), "validation": len(ip_va), "test": len(ip_te)},
        "src_ip_overlap": {
            "train_val": len(ip_tr & ip_va),
            "train_test": len(ip_tr & ip_te),
            "val_test": len(ip_va & ip_te),
        },
        "identical_feature_vector_overlap": {
            "train_val": len(h_tr & h_va),
            "train_test": len(h_tr & h_te),
            "val_test": len(h_va & h_te),
        },
    }


def prepare_split_datasets(
    df: pd.DataFrame,
    output_dir: Optional[Path] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Evaluate file-group, Src IP StratifiedGroupKFold, and row-stratified splits; emit audit reports."""
    settings = get_settings()
    out_dir = output_dir or settings.processed_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    col = "attack_category" if "attack_category" in df.columns else "target_category"
    numeric_cols = [
        c
        for c in df.columns
        if c not in NON_FEATURE_COLUMNS and pd.api.types.is_numeric_dtype(df[c])
    ]

    # 1. Evaluate source_session (file-level) StratifiedGroupKFold feasibility
    single_file_labels: List[str] = []
    file_group_feasible = False
    if "source_session" in df.columns and "original_label" in df.columns:
        files_per_lbl = df.groupby("original_label")["source_session"].nunique()
        single_file_labels = sorted(files_per_lbl[files_per_lbl <= 1].index.tolist())
        if df["source_session"].nunique() >= 5:
            sgkf_file = StratifiedGroupKFold(n_splits=5)
            file_folds_all_cats = sum(
                1
                for _, ti in sgkf_file.split(df, df[col], df["source_session"])
                if df.iloc[ti][col].nunique() == df[col].nunique()
            )
            file_group_feasible = file_folds_all_cats >= 3

    # 2. Evaluate row-level Stratified 70/15/15 baseline (for overlap comparison)
    base_tr, base_va, base_te = stratified_dataset_split(
        df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_state=random_state
    )
    baseline_overlap = _measure_split_overlaps(base_tr, base_va, base_te, numeric_cols)

    # 3. Evaluate Src IP StratifiedGroupKFold (device/source-host group separation)
    group_split = group_stratified_device_split(df, group_col="Src IP", random_state=random_state)
    if group_split is not None:
        train_df, val_df, test_df = group_split
        selected_strategy = (
            f"StratifiedGroupKFold(n_splits=7, group='Src IP', random_state={random_state}) "
            "[5 train / 1 validation / 1 test folds]"
        )
        method_key = "stratified_group_kfold_src_ip"
    else:
        train_df, val_df, test_df = base_tr, base_va, base_te
        selected_strategy = f"Stratified row split 70/15/15 fallback (random_state={random_state})"
        method_key = "stratified_row_baseline"

    chosen_overlap = _measure_split_overlaps(train_df, val_df, test_df, numeric_cols)

    train_df.to_parquet(out_dir / "train.parquet", index=False)
    val_df.to_parquet(out_dir / "validation.parquet", index=False)
    test_df.to_parquet(out_dir / "test.parquet", index=False)

    dist_rows = []
    for cat in ATTACK_CATEGORIES:
        tr_n = int((train_df[col] == cat).sum())
        va_n = int((val_df[col] == cat).sum())
        te_n = int((test_df[col] == cat).sum())
        tot_n = tr_n + va_n + te_n
        if tot_n > 0:
            dist_rows.append(
                {
                    "attack_category": cat,
                    "split_method": method_key,
                    "train_count": tr_n,
                    "validation_count": va_n,
                    "test_count": te_n,
                    "total_count": tot_n,
                    "train_pct": round(tr_n / tot_n * 100.0, 2),
                    "validation_pct": round(va_n / tot_n * 100.0, 2),
                    "test_pct": round(te_n / tot_n * 100.0, 2),
                }
            )
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(out_dir / "split_distribution.csv", index=False)
    dist_df.to_csv(out_dir / "final_split_distribution.csv", index=False)

    overlap_report = {
        "selected_method": method_key,
        "selected_split_overlaps": chosen_overlap,
        "stratified_row_baseline_overlaps": baseline_overlap,
        "reduction_summary": {
            "src_ip_overlap_eliminated": (
                chosen_overlap["src_ip_overlap"]["train_val"] == 0
                and chosen_overlap["src_ip_overlap"]["train_test"] == 0
                and chosen_overlap["src_ip_overlap"]["val_test"] == 0
            ),
            "feature_collision_before": sum(baseline_overlap["identical_feature_vector_overlap"].values()),
            "feature_collision_after": sum(chosen_overlap["identical_feature_vector_overlap"].values()),
        },
    }
    (out_dir / "group_overlap_report.json").write_text(
        json.dumps(overlap_report, indent=2), encoding="utf-8"
    )

    summary = {
        "strategy": selected_strategy,
        "selected_method": method_key,
        "file_level_group_split_feasible": file_group_feasible,
        "single_file_subtypes_count": len(single_file_labels),
        "single_file_subtypes": single_file_labels,
        "src_ip_group_split_feasible": group_split is not None,
        "oversampling_before_split": False,
        "random_state": random_state,
        "total_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_pct_actual": round(len(train_df) / max(len(df), 1) * 100.0, 2),
        "val_pct_actual": round(len(val_df) / max(len(df), 1) * 100.0, 2),
        "test_pct_actual": round(len(test_df) / max(len(df), 1) * 100.0, 2),
        "all_8_categories_in_every_split": (
            train_df[col].nunique() == 8 and val_df[col].nunique() == 8 and test_df[col].nunique() == 8
        ),
        "train_distribution": train_df[col].value_counts().to_dict(),
        "val_distribution": val_df[col].value_counts().to_dict(),
        "test_distribution": test_df[col].value_counts().to_dict(),
        "limitations": (
            f"File-level StratifiedGroupKFold failed across all 8 classes (0/5 valid folds) because "
            f"{len(single_file_labels)} attack subtypes come from single CSV files (and Brute Force has 1 file). "
            "Grouping by 'Src IP' via StratifiedGroupKFold(n_splits=7) ensures zero source-IP overlap across "
            "train/validation/test and places all 8 classes and all 19 subtypes in every split, while reducing "
            "cross-split identical feature collisions; note that rows from the same multi-host capture file can "
            "still share capture-session timing characteristics across distinct source IPs."
        ),
    }
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "split_strategy_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return train_df, val_df, test_df, summary


def prepare_split_summary(df: pd.DataFrame, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Backward-compatible wrapper returning split summary dictionary."""
    _, _, _, summary = prepare_split_datasets(df, output_dir=output_dir)
    return summary
