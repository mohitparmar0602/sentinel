"""Tests for label mapping, cleaning, chronological splitting, and preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.constants import ATTACK_CATEGORIES
from src.data.cleaner import chronological_session_split, clean_traffic_dataframe
from src.data.feature_engineering import (
    build_preprocessing_pipeline,
    encode_target_labels,
    engineer_flow_features,
)
from src.data.loader import map_raw_label_to_category


def _make_sample_df() -> pd.DataFrame:
    rows = []
    for i in range(20):
        cat = "Benign" if i < 10 else "DDoS"
        raw = "BenignTraffic" if i < 10 else "DDoS-UDP_Flood"
        rows.append(
            {
                "Flow ID": f"f-{i}",
                "Src IP": "192.168.1.10",
                "Dst IP": "8.8.8.8",
                "Src Port": 40000 + i,
                "Dst Port": 443 if i < 10 else 80,
                "Protocol": 6 if i < 10 else 17,
                "Timestamp": f"2023-05-01 10:00:{i:02d}",
                "Flow Duration": 1000.0 + i * 10,
                "Total Fwd Packet": 10 + (i if i < 10 else i * 50),
                "Total Bwd packets": 8,
                "Total Length of Fwd Packet": 1200,
                "Total Length of Bwd Packet": 900,
                "Flow Bytes/s": 2100.0,
                "Flow Packets/s": 18.0 if i < 10 else 5000.0,
                "Flow IAT Mean": 50.0,
                "SYN Flag Count": 1,
                "ACK Flag Count": 5,
                "raw_label": raw,
                "target_category": cat,
                "source_session": "session_a.csv",
            }
        )
    # Add an exact duplicate and a corrupted negative-duration row
    rows.append(dict(rows[0]))
    corrupted = dict(rows[1])
    corrupted["Flow Duration"] = -5.0
    rows.append(corrupted)
    return pd.DataFrame(rows)


def test_label_mapping_covers_capstone_categories() -> None:
    assert map_raw_label_to_category("BenignTraffic") == "Benign"
    assert map_raw_label_to_category("DoS-UDP_Flood") == "DoS"
    assert map_raw_label_to_category("DDoS-ICMP_Flood") == "DDoS"
    assert map_raw_label_to_category("Recon-PortScan") == "Reconnaissance"
    assert map_raw_label_to_category("SqlInjection") == "Web-based"
    assert map_raw_label_to_category("DictionaryBruteForce") == "Brute Force"
    assert map_raw_label_to_category("MITM-ArpSpoofing") == "Spoofing"
    assert map_raw_label_to_category("Mirai-udpplain") == "Mirai"


def test_cleaning_splitting_and_pipeline() -> None:
    df = _make_sample_df()
    cleaned, report = clean_traffic_dataframe(df)
    assert report.corrupted_dropped == 1
    assert report.duplicates_dropped == 1
    assert len(cleaned) == 20

    train_df, val_df, test_df = chronological_session_split(cleaned, 0.70, 0.15, 0.15)
    assert len(train_df) + len(val_df) + len(test_df) == len(cleaned)
    assert set(train_df["target_category"]) <= set(ATTACK_CATEGORIES)

    X_train = engineer_flow_features(train_df)
    X_test = engineer_flow_features(test_df)
    preprocessor = build_preprocessing_pipeline()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    assert X_train_t.shape[1] == X_test_t.shape[1]
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()

    y_train, classes = encode_target_labels(train_df["target_category"])
    assert len(y_train) == len(train_df)
    assert set(classes) == {"Benign", "DDoS"}
