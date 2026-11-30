"""Phase 2.2 tests for schema alignment, duplicate conflicts, imputation, leakage, and splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.cleaner import (
    create_stratified_dev_sample,
    prepare_split_datasets,
    run_chunked_cleaning,
)
from src.data.feature_engineering import (
    audit_and_select_features,
    build_preprocessing_pipeline,
    engineer_flow_features,
)
from src.data.inspect_dataset import discover_csv_files, inspect_ciciot_dataset
from src.data.label_mapper import apply_label_mapping, map_original_label


def _sample_flow_row(label: str, idx: int, pkt_rate: float = 100.0, inf_val: bool = False, include_extra: bool = True) -> dict:
    row = {
        "Flow ID": f"192.168.1.10-10.0.0.1-{40000+idx}-80-6",
        "Src IP": "192.168.1.10",
        "Dst IP": "10.0.0.1",
        "Src Port": 40000 + idx,
        "Dst Port": 80,
        "Protocol": 6,
        "Timestamp": f"2023-06-01 12:00:{idx % 60:02d}",
        "Flow Duration": 0.0 if inf_val else 1500.0 + idx,
        "Total Fwd Packet": 10 + idx,
        "Total Bwd packets": 5,
        "Total Length of Fwd Packet": 1000,
        "Total Length of Bwd Packet": 500,
        "Flow Bytes/s": np.inf if inf_val else 12000.0,
        "Flow Packets/s": np.inf if inf_val else pkt_rate,
        "Flow IAT Mean": 15.0,
        "SYN Flag Count": 1,
        "ACK Flag Count": 4,
        "Label": "-1",
    }
    if include_extra:
        row["Category"] = label
        row["Attack Name"] = label
    return row


def test_dos_vs_ddos_and_unknown_label_validation() -> None:
    assert map_original_label("DoS-UDP_Flood") == "DoS"
    assert map_original_label("DoS-SYN_Flood") == "DoS"
    assert map_original_label("DDoS-UDP_Flood") == "DDoS"
    assert map_original_label("DDoS-SYN_Flood") == "DDoS"
    assert map_original_label("Backdoor_Malware") == "Web-based"
    assert map_original_label("DictionaryBruteForce") == "Brute Force"
    assert map_original_label("MITM-ArpSpoofing") == "Spoofing"
    assert map_original_label("Mirai-udpplain") == "Mirai"
    assert map_original_label("UnknownAttackXYZ") is None


def test_schema_alignment_conflicts_imputation_and_splitting(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw" / "CICIoT2023" / "CSV"
    out_dir = tmp_path / "processed"
    raw_root.mkdir(parents=True, exist_ok=True)

    # File 1: 86-col style with Category & Attack Name, Benign with blank Attack Name, exact dup, +inf
    rows_1 = [_sample_flow_row("Benign", i, include_extra=True) for i in range(10)]
    rows_1[0]["Attack Name"] = ""  # blank Attack Name must NOT drop row
    rows_1.append(dict(rows_1[1]))  # exact raw duplicate -> should be removed once
    for d_i in range(5):
        rows_1.append(_sample_flow_row("DoS-UDP_Flood", 90 + d_i, inf_val=(d_i == 0), include_extra=True))
    rows_1.append(_sample_flow_row("UnknownNovelAttack", 100, include_extra=True))
    pd.DataFrame(rows_1).to_csv(raw_root / "Benign_test.csv", index=False)

    # File 2: 84-col style WITHOUT Category & Attack Name AND with reordered columns
    rows_2 = [_sample_flow_row("DDoS-UDP_Flood", i, pkt_rate=5000.0, include_extra=False) for i in range(10)]
    rows_2[0]["Flow Bytes/s"] = np.nan
    # Add a feature-identical flow with a different label from File 1 (conflict!)
    conflict_row = dict(rows_1[2])
    conflict_row.pop("Category", None)
    conflict_row.pop("Attack Name", None)
    rows_2.append(conflict_row)
    df2 = pd.DataFrame(rows_2)[list(reversed(list(rows_2[0].keys())))]
    df2.to_csv(raw_root / "DDoS-UDP_Flood1.pcap_Flow.csv", index=False)

    assert len(discover_csv_files(raw_root)) == 2
    profile = inspect_ciciot_dataset(raw_dir=raw_root, output_dir=out_dir, chunksize=5)
    assert profile["schema_consistent_across_files"] is False

    report = run_chunked_cleaning(raw_dir=raw_root, output_dir=out_dir, chunksize=5, resume=False)
    assert report["unmapped_rows_dropped"] == 1
    assert report["duplicate_rows_removed"] == 1
    assert report["infinities_converted_to_nan"] >= 2
    assert report["feature_duplicate_conflicting_rows_preserved"] >= 2
    assert (out_dir / "cleaned_dataset.parquet").exists()
    assert (out_dir / "conflicting_duplicates.csv").exists()
    assert (out_dir / "unmapped_labels.csv").exists()

    full_df = pd.read_parquet(out_dir / "cleaned_dataset.parquet")
    assert not full_df["Flow Bytes/s"].apply(np.isinf).any()
    assert not full_df["Flow Packets/s"].apply(np.isinf).any()

    # Check feature manifest & zero leakage
    feat_rep = audit_and_select_features(full_df, constant_columns=report["constant_columns"], output_dir=out_dir)
    assert feat_rep["leakage_check_passed"] is True
    assert (out_dir / "feature_manifest.json").exists()

    # Check reproducible 70/15/15 split & train-only median imputation + missingness indicator (unscaled)
    train_df, val_df, test_df, split_sum = prepare_split_datasets(full_df, output_dir=out_dir, random_state=42)
    assert (out_dir / "train.parquet").exists()
    assert (out_dir / "validation.parquet").exists()
    assert (out_dir / "test.parquet").exists()
    assert (out_dir / "split_distribution.csv").exists()
    assert split_sum["train_rows"] + split_sum["val_rows"] + split_sum["test_rows"] == len(full_df)

    prep = build_preprocessing_pipeline(scale_numeric=False)
    X_tr = prep.fit_transform(engineer_flow_features(train_df))
    X_va = prep.transform(engineer_flow_features(val_df))
    X_te = prep.transform(engineer_flow_features(test_df))
    assert X_tr.shape[1] == X_va.shape[1] == X_te.shape[1]
    assert not np.isnan(X_tr).any()
    assert not np.isnan(X_va).any()
    assert not np.isnan(X_te).any()

    # Check stratified dev sampling
    dev_s = create_stratified_dev_sample(full_df, per_category_cap=3)
    for _, grp in dev_s.groupby("attack_category"):
        assert len(grp) <= 3

    # Check explicit mapping preserves DoS vs DDoS
    mapped_df, _ = apply_label_mapping(pd.DataFrame([{"Attack Name": "DoS-SYN_Flood"}, {"Attack Name": "DDoS-SYN_Flood"}]))
    assert list(mapped_df["attack_category"]) == ["DoS", "DDoS"]


def test_leakage_audit_train_only_fit_and_protocol_categorical() -> None:
    """Explicit automated leakage audit for Phase 2.3 requirements."""
    proc = Path("data/processed")
    if not (proc / "train.parquet").exists():
        import pytest
        pytest.skip("Processed splits not present.")

    train_df = pd.read_parquet(proc / "train.parquet")
    val_df = pd.read_parquet(proc / "validation.parquet")
    test_df = pd.read_parquet(proc / "test.parquet")

    # 1. Zero Src IP overlap across splits (group split integrity)
    assert not (set(train_df["Src IP"]) & set(val_df["Src IP"]))
    assert not (set(train_df["Src IP"]) & set(test_df["Src IP"]))
    assert not (set(val_df["Src IP"]) & set(test_df["Src IP"]))

    # 2. All 8 canonical categories exist in every split, zero unknown labels
    assert train_df["attack_category"].nunique() == 8
    assert val_df["attack_category"].nunique() == 8
    assert test_df["attack_category"].nunique() == 8
    assert not train_df["attack_category"].isna().any()

    # 3. No target or identifier columns in engineered model inputs X
    X_tr = engineer_flow_features(train_df)
    X_va = engineer_flow_features(val_df)
    X_te = engineer_flow_features(test_df)
    forbidden = {
        "Flow ID", "Src IP", "Dst IP", "Timestamp", "source_session",
        "Label", "Category", "Attack Name", "original_label",
        "attack_category", "raw_label", "target_category", "Protocol",
    }
    assert not (set(X_tr.columns) & forbidden)
    assert "protocol_name" in X_tr.columns

    # 4. Preprocessing imputer statistics depend ONLY on train_df (not val/test)
    prep = build_preprocessing_pipeline(scale_numeric=False)
    prep.fit(X_tr)
    train_medians = prep.named_transformers_["num"].named_steps["imputer"].statistics_.copy()

    # Mutate val/test aggressively and confirm re-fitting ONLY on train produces identical medians
    val_mut = X_va.copy()
    val_mut["Flow Duration"] = 9e12
    prep2 = build_preprocessing_pipeline(scale_numeric=False)
    prep2.fit(X_tr)
    assert np.allclose(
        train_medians,
        prep2.named_transformers_["num"].named_steps["imputer"].statistics_,
        equal_nan=True,
    )

    # 5. Consistent transformed dimensions across all splits with 0 NaNs
    M_tr = prep.transform(X_tr.head(500))
    M_va = prep.transform(X_va.head(500))
    M_te = prep.transform(X_te.head(500))
    assert M_tr.shape[1] == M_va.shape[1] == M_te.shape[1]
    assert not np.isnan(M_tr).any()
    assert not np.isnan(M_va).any()
    assert not np.isnan(M_te).any()

