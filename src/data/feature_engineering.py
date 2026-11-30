"""Feature engineering and scikit-learn preprocessing pipeline for IoT flow data."""

from __future__ import annotations

import ipaddress
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.constants import ATTACK_CATEGORIES

# Core flow features aligned with the capstone report and CICIoT2023 CICFlowMeter schema
CORE_NUMERIC_FEATURES: List[str] = [
    "Src Port",
    "Dst Port",
    "Flow Duration",
    "Total Fwd Packet",
    "Total Bwd packets",
    "Total Length of Fwd Packet",
    "Total Length of Bwd Packet",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Packet Length Min",
    "Packet Length Max",
    "Packet Length Mean",
    "Packet Length Std",
    "Average Packet Size",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "Down/Up Ratio",
    "Fwd Header Length",
    "Bwd Header Length",
    "FWD Init Win Bytes",
    "Bwd Init Win Bytes",
    "Active Mean",
    "Idle Mean",
    # Engineered features
    "total_packets",
    "total_bytes",
    "bytes_per_packet",
    "fwd_bwd_packet_ratio",
    "syn_ack_ratio",
]

CORE_CATEGORICAL_FEATURES: List[str] = [
    "protocol_name",
    "traffic_direction",
]

PROTOCOL_NUM_MAP: Dict[str, str] = {
    "6": "TCP",
    "6.0": "TCP",
    "17": "UDP",
    "17.0": "UDP",
    "1": "ICMP",
    "1.0": "ICMP",
    "0": "HOPOPT",
    "0.0": "HOPOPT",
    "2": "IGMP",
    "47": "GRE",
}


def _is_private_ip(ip_str: Any) -> bool:
    """Safely check whether an IP string belongs to RFC1918/private/local address space."""
    if not isinstance(ip_str, str) or not ip_str.strip():
        return True
    try:
        addr = ipaddress.ip_address(ip_str.strip())
        return addr.is_private or addr.is_loopback or addr.is_link_local
    except ValueError:
        return True


def infer_direction(src_ip: Any, dst_ip: Any) -> str:
    """Infer flow direction (Outbound, Inbound, or Internal) from source and destination IPs."""
    src_priv = _is_private_ip(src_ip)
    dst_priv = _is_private_ip(dst_ip)
    if src_priv and dst_priv:
        return "Internal"
    if src_priv and not dst_priv:
        return "Outbound"
    if not src_priv and dst_priv:
        return "Inbound"
    return "External"


def normalize_protocol(value: Any) -> str:
    """Normalize IANA protocol number or string to canonical protocol label."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "OTHER"
    s = str(value).strip().upper()
    if s in {"TCP", "UDP", "ICMP", "ARP", "IGMP", "GRE", "HTTP", "HTTPS", "DNS"}:
        return s
    return PROTOCOL_NUM_MAP.get(s, f"PROTO_{s}" if s.isdigit() else "OTHER")


def engineer_flow_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive standardized flow features from raw CICFlowMeter / live-captured metadata.

    Handles missing columns gracefully so both CICIoT2023 CSVs and live Scapy flows
    share the exact same feature schema.
    """
    out = pd.DataFrame(index=df.index)

    # Map numeric columns with safe coercion and 0.0 fallback if absent
    raw_numeric_cols = [c for c in CORE_NUMERIC_FEATURES if c not in {
        "total_packets", "total_bytes", "bytes_per_packet", "fwd_bwd_packet_ratio", "syn_ack_ratio"
    }]
    for col in raw_numeric_cols:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            out[col] = series
        else:
            out[col] = np.nan

    # Engineered interaction features
    fwd_pkts = out["Total Fwd Packet"].fillna(0.0)
    bwd_pkts = out["Total Bwd packets"].fillna(0.0)
    fwd_bytes = out["Total Length of Fwd Packet"].fillna(0.0)
    bwd_bytes = out["Total Length of Bwd Packet"].fillna(0.0)

    out["total_packets"] = fwd_pkts + bwd_pkts
    out["total_bytes"] = fwd_bytes + bwd_bytes
    out["bytes_per_packet"] = out["total_bytes"] / np.maximum(out["total_packets"], 1.0)
    out["fwd_bwd_packet_ratio"] = fwd_pkts / np.maximum(bwd_pkts, 1.0)
    out["syn_ack_ratio"] = out["SYN Flag Count"].fillna(0.0) / np.maximum(
        out["ACK Flag Count"].fillna(0.0), 1.0
    )

    # Categorical protocol & direction
    if "Protocol" in df.columns:
        out["protocol_name"] = df["Protocol"].map(normalize_protocol)
    elif "protocol" in df.columns:
        out["protocol_name"] = df["protocol"].map(normalize_protocol)
    else:
        out["protocol_name"] = "TCP"

    if "Src IP" in df.columns and "Dst IP" in df.columns:
        out["traffic_direction"] = [
            infer_direction(s, d) for s, d in zip(df["Src IP"], df["Dst IP"])
        ]
    elif "direction" in df.columns:
        out["traffic_direction"] = df["direction"].astype(str)
    else:
        out["traffic_direction"] = "Internal"

    return out


def build_preprocessing_pipeline(scale_numeric: bool = False) -> ColumnTransformer:
    """Create the unfitted ColumnTransformer for numeric imputation (+indicators) and OHE.

    ``scale_numeric=False`` (default) avoids unnecessary scaling for tree-based algorithms
    (Random Forest, XGBoost). Set ``scale_numeric=True`` for distance/linear models.
    """
    num_steps: List[Tuple[str, Any]] = [
        (
            "imputer",
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        )
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=num_steps)
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, CORE_NUMERIC_FEATURES),
            ("cat", categorical_transformer, CORE_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Extract clean human-readable feature names from a fitted ColumnTransformer."""
    try:
        raw_names = list(preprocessor.get_feature_names_out())
        return [name.split("__", 1)[-1] for name in raw_names]
    except Exception:
        return list(CORE_NUMERIC_FEATURES)


def save_preprocessing_artifacts(
    preprocessor: ColumnTransformer,
    class_names: List[str],
    output_dir: Path,
) -> Path:
    """Persist fitted preprocessing pipeline and class label ordering together."""
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "preprocessing_pipeline.joblib"
    payload = {
        "preprocessor": preprocessor,
        "numeric_features": CORE_NUMERIC_FEATURES,
        "categorical_features": CORE_CATEGORICAL_FEATURES,
        "transformed_feature_names": get_transformed_feature_names(preprocessor),
        "class_names": class_names,
    }
    joblib.dump(payload, artifact_path)
    return artifact_path


def load_preprocessing_artifacts(artifact_path: Path) -> Dict[str, Any]:
    """Load persisted preprocessing pipeline and metadata."""
    return joblib.load(artifact_path)


def encode_target_labels(
    series: pd.Series, class_order: Optional[List[str]] = None
) -> Tuple[np.ndarray, List[str]]:
    """Encode canonical target category names into integer indices deterministically."""
    ordered = class_order or [c for c in ATTACK_CATEGORIES if c in set(series.unique())]
    mapping = {label: idx for idx, label in enumerate(ordered)}
    encoded = series.map(mapping).to_numpy(dtype=np.int64)
    return encoded, ordered


def audit_and_select_features(
    df: pd.DataFrame,
    constant_columns: Optional[List[str]] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Audit candidate columns, Protocol encoding, and write one authoritative feature_manifest.json."""
    constant_set = set(constant_columns or [])
    leakage_identifiers = [
        c
        for c in ("Flow ID", "Src IP", "Dst IP", "Timestamp", "source_session", "source_file")
        if c in df.columns
    ]
    target_columns = [
        c
        for c in (
            "Label",
            "Category",
            "Attack Name",
            "original_label",
            "attack_category",
            "raw_label",
            "target_category",
        )
        if c in df.columns
    ]

    engineered_numeric = [
        "total_packets",
        "total_bytes",
        "bytes_per_packet",
        "fwd_bwd_packet_ratio",
        "syn_ack_ratio",
    ]
    base_numeric = [c for c in CORE_NUMERIC_FEATURES if c not in set(engineered_numeric)]
    selected_numeric_source = [
        c for c in base_numeric if c in df.columns and c not in constant_set
    ]
    unavailable_or_constant = [c for c in base_numeric if c not in selected_numeric_source]
    selected_features = selected_numeric_source + engineered_numeric + CORE_CATEGORICAL_FEATURES

    # Explicit data leakage assertion: no target or identifier in selected features
    forbidden = set(leakage_identifiers) | set(target_columns)
    assert not (set(selected_features) & forbidden), "Leakage column found in selected features!"

    # Protocol encoding audit (categorical, never continuous numeric)
    proto_unique: List[Any] = []
    proto_counts: Dict[str, int] = {}
    proto_dtype = "missing"
    if "Protocol" in df.columns:
        proto_dtype = str(df["Protocol"].dtype)
        proto_unique = sorted(df["Protocol"].dropna().unique().tolist())
        proto_counts = {str(k): int(v) for k, v in df["Protocol"].value_counts(dropna=False).to_dict().items()}
    mapped_proto_counts = (
        {str(k): int(v) for k, v in df["Protocol"].map(normalize_protocol).value_counts().to_dict().items()}
        if "Protocol" in df.columns
        else {}
    )
    protocol_audit = {
        "raw_column": "Protocol",
        "raw_dtype": proto_dtype,
        "observed_unique_values": [float(v) if isinstance(v, (int, float, np.number)) else str(v) for v in proto_unique],
        "raw_value_counts": proto_counts,
        "mapped_categorical_feature": "protocol_name",
        "mapped_value_counts": mapped_proto_counts,
        "treated_as_categorical": True,
        "encoder": "OneHotEncoder(handle_unknown='ignore', sparse_output=False)",
        "justification": (
            "IANA protocol numbers (0=HOPOPT, 6=TCP, 17=UDP) are nominal codes without continuous metric "
            "ordering; numeric Protocol is excluded from numeric features and encoded via protocol_name OHE."
        ),
    }

    # Build authoritative candidate, selected, and excluded lists with reasons, dtypes, encodings
    selected_set = set(selected_numeric_source)
    excluded_features: List[Dict[str, str]] = []
    candidate_features: List[Dict[str, str]] = []

    for col in sorted(df.columns):
        dtype_str = str(df[col].dtype)
        if col in target_columns:
            candidate_features.append({"feature": col, "role": "target_metadata", "dtype": dtype_str})
            excluded_features.append({"feature": col, "dtype": dtype_str, "reason": "target_label_or_raw_label"})
        elif col in leakage_identifiers:
            candidate_features.append({"feature": col, "role": "identifier", "dtype": dtype_str})
            excluded_features.append({"feature": col, "dtype": dtype_str, "reason": "leakage_identifier"})
        elif col in constant_set:
            candidate_features.append({"feature": col, "role": "constant_source", "dtype": dtype_str})
            excluded_features.append({"feature": col, "dtype": dtype_str, "reason": "constant_zero_variance"})
        elif col == "Protocol":
            candidate_features.append({"feature": col, "role": "categorical_source", "dtype": dtype_str})
            excluded_features.append({
                "feature": col,
                "dtype": dtype_str,
                "reason": "replaced_by_categorical_encoding (protocol_name via OneHotEncoder)",
            })
        elif col in selected_set:
            candidate_features.append({"feature": col, "role": "numeric_source", "dtype": dtype_str})
        else:
            candidate_features.append({"feature": col, "role": "deferred_numeric_source", "dtype": dtype_str})
            excluded_features.append({
                "feature": col,
                "dtype": dtype_str,
                "reason": "deferred_redundant_cicflowmeter_stat (excluded from compact live-parity allowlist)",
            })

    for eng_col in engineered_numeric:
        candidate_features.append({"feature": eng_col, "role": "engineered_numeric", "dtype": "float64"})
    for cat_col in CORE_CATEGORICAL_FEATURES:
        candidate_features.append({"feature": cat_col, "role": "engineered_categorical", "dtype": "string"})

    data_types: Dict[str, str] = {}
    encoding_requirements: Dict[str, str] = {}
    for col in selected_numeric_source:
        data_types[col] = str(df[col].dtype)
        encoding_requirements[col] = "median_imputation_with_missing_indicator (unscaled for trees)"
    for col in engineered_numeric:
        data_types[col] = "float64"
        encoding_requirements[col] = "median_imputation_with_missing_indicator (unscaled for trees)"
    for col in CORE_CATEGORICAL_FEATURES:
        data_types[col] = "string (categorical)"
        encoding_requirements[col] = "most_frequent_imputation + OneHotEncoder(handle_unknown='ignore')"

    report = {
        "manifest_version": "2.3-authoritative",
        "list_definitions": {
            "candidate_features": "All aligned source columns plus derived flow-level features inspected before selection.",
            "selected_features": "Final 40 model inputs (33 numeric source + 5 engineered numeric + 2 categorical) permitted into X.",
            "allowlist_numeric_source_features": "Identical to selected_numeric_source_features (33 numeric source features).",
            "excluded_features": "All source columns excluded from X with explicit justification.",
        },
        "candidate_feature_count": len(candidate_features),
        "selected_feature_count": len(selected_features),
        "total_retained_features": len(selected_features),
        "candidate_features": candidate_features,
        "selected_features": selected_features,
        "selected_numeric_source_features": selected_numeric_source,
        "allowlist_numeric_source_features": selected_numeric_source,
        "retained_source_features": selected_numeric_source,
        "engineered_numeric_features": engineered_numeric,
        "engineered_features": engineered_numeric + CORE_CATEGORICAL_FEATURES,
        "categorical_features": CORE_CATEGORICAL_FEATURES,
        "excluded_features": excluded_features,
        "excluded_target_columns": target_columns,
        "excluded_leakage_identifiers": leakage_identifiers,
        "excluded_constant_columns": sorted(constant_set),
        "unavailable_candidate_features": unavailable_or_constant,
        "data_types": data_types,
        "encoding_requirements": encoding_requirements,
        "protocol_encoding_audit": protocol_audit,
        "scaling_default_for_trees": False,
        "missing_value_indicators_enabled": True,
        "leakage_check_passed": True,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "feature_manifest.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        (output_dir / "feature_selection_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return report
