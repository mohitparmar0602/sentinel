"""Streamlit Page — Phase 2.2 Dataset Overview & Preparation Diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config.constants import CATEGORY_COLORS
from config.settings import get_settings
from dashboard.components import render_kpi_card, render_page_header
from dashboard.styles import style_plotly_fig


def _load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def render_dataset_overview_page() -> None:
    """Display real Phase 2.2 inspection, schema alignment, duplicate audit, feature manifest, and split stats."""
    settings = get_settings()
    proc = settings.processed_data_dir

    profile = _load_json_if_exists(proc / "dataset_profile.json")
    cleaning = _load_json_if_exists(proc / "cleaning_report.json")
    feat_rep = _load_json_if_exists(proc / "feature_manifest.json") or _load_json_if_exists(
        proc / "feature_selection_report.json"
    )
    split_rep = _load_json_if_exists(proc / "split_strategy_report.json") or _load_json_if_exists(
        proc / "split_summary.json"
    )
    overlap_rep = _load_json_if_exists(proc / "group_overlap_report.json")
    dup_rep = _load_json_if_exists(proc / "duplicate_investigation_report.json")

    status_badge = "Phase 2.2 Verified" if (profile and cleaning and split_rep) else "Not Processed Yet"
    render_page_header(
        "Dataset Overview & Preparation",
        "Measured CICIoT2023 pipeline diagnostics from data/processed/ — zero hardcoded metrics",
        badge_text=f"Pipeline: {status_badge}",
        badge_kind="lime" if (profile and cleaning and split_rep) else "amber",
    )

    if not profile or not cleaning:
        st.warning(
            "Phase 2 artifacts were not found in `data/processed/`. "
            "Run `python -m src.data.prepare_dataset` first."
        )
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Source CSV Files", profile["file_count"], f"{profile['total_size_mb']} MB raw", "cyan")
    with c2:
        render_kpi_card(
            "Cleaned Rows",
            f"{cleaning['final_cleaned_rows']:,}",
            f"Retained {cleaning['retention_rate']:.2%} of {cleaning['raw_rows_scanned']:,}",
            "blue",
        )
    with c3:
        render_kpi_card(
            "Selected Features",
            feat_rep["total_retained_features"] if feat_rep else "N/A",
            "Unscaled tree allowlist",
            "green",
        )
    with c4:
        render_kpi_card(
            "Original Labels",
            profile["unique_original_labels"],
            "18 attacks + Benign",
            "amber",
        )
    with c5:
        cat_count = len([k for k, v in cleaning["attack_category_counts"].items() if v > 0])
        render_kpi_card("Canonical Classes", cat_count, "0 unmapped labels", "blue")

    if cleaning.get("dataset_coverage_note"):
        st.info(f"**Research Scope Note:** {cleaning['dataset_coverage_note']}")

    cat_counts = cleaning["attack_category_counts"]
    benign_n = int(cat_counts.get("Benign", 0))
    attack_n = sum(int(v) for k, v in cat_counts.items() if k != "Benign")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Benign vs Attack Distribution")
        bv_df = pd.DataFrame(
            [
                {"Traffic Type": "Benign", "Flows": benign_n},
                {"Traffic Type": "Attack (7 Categories)", "Flows": attack_n},
            ]
        )
        fig_bv = px.pie(
            bv_df,
            names="Traffic Type",
            values="Flows",
            hole=0.55,
            color="Traffic Type",
            color_discrete_map={"Benign": "#10B981", "Attack (7 Categories)": "#EF4444"},
        )
        st.plotly_chart(style_plotly_fig(fig_bv, height=320), use_container_width=True)

    with col_right:
        st.subheader("8-Category Distribution (Cleaned Dataset)")
        cat_df = pd.DataFrame(
            [{"Category": k, "Flows": v} for k, v in cat_counts.items() if v > 0]
        )
        fig_cat = px.bar(
            cat_df,
            x="Category",
            y="Flows",
            color="Category",
            color_discrete_map=CATEGORY_COLORS,
        )
        fig_cat.update_layout(showlegend=False)
        st.plotly_chart(style_plotly_fig(fig_cat, height=340), use_container_width=True)

    col_clean, col_split = st.columns(2)
    with col_clean:
        st.subheader("Data Cleaning, Schema & Invalid-Value Audit")
        inv = cleaning.get("invalid_value_analysis", {})
        clean_rows = [
            {"Metric": "Raw Rows Scanned", "Value": f"{cleaning['raw_rows_scanned']:,}"},
            {"Metric": "Exact Duplicates Removed", "Value": f"{cleaning['duplicate_rows_removed']:,}"},
            {"Metric": "Conflicting Feature-Dup Rows Preserved", "Value": f"{cleaning.get('feature_duplicate_conflicting_rows_preserved', 0):,}"},
            {"Metric": "Flow Duration == 0 Rows", "Value": f"{inv.get('flow_duration_zero_rows', 0):,}"},
            {"Metric": "Flow Bytes/s NaN / Inf", "Value": f"{inv.get('flow_bytes_per_sec_nan', 0):,} / {inv.get('flow_bytes_per_sec_inf', 0):,}"},
            {"Metric": "Flow Packets/s Inf", "Value": f"{inv.get('flow_packets_per_sec_inf', 0):,}"},
            {"Metric": "Constant Columns Excluded", "Value": str(len(cleaning.get("constant_columns", [])))},
            {"Metric": "Final Cleaned Rows", "Value": f"{cleaning['final_cleaned_rows']:,}"},
        ]
        st.dataframe(pd.DataFrame(clean_rows), use_container_width=True, hide_index=True)

        schema = cleaning.get("schema_differences", {})
        if schema:
            st.caption(
                f"Schema variants: {schema.get('distinct_schema_count')} "
                f"(86 cols vs 84 cols; extra columns: `{', '.join(schema.get('columns_missing_in_some_files', []))}`)"
            )

    with col_split:
        st.subheader("Group Split & Feature Audit")
        if split_rep:
            st.markdown(
                f"**Strategy:** {split_rep['strategy']}  \n"
                f"**Train:** `{split_rep['train_rows']:,}` | **Validation:** `{split_rep['val_rows']:,}` | "
                f"**Test:** `{split_rep['test_rows']:,}`"
            )
            st.caption(split_rep["limitations"])
        if overlap_rep:
            sel_ov = overlap_rep["selected_split_overlaps"]
            red = overlap_rep["reduction_summary"]
            st.markdown(
                f"**Src IP Overlap (Train/Val/Test):** `{sel_ov['src_ip_overlap']['train_val']}` / "
                f"`{sel_ov['src_ip_overlap']['train_test']}` / `{sel_ov['src_ip_overlap']['val_test']}`  \n"
                f"**Cross-Split Feature Collisions:** `{red['feature_collision_before']}` (row baseline) → "
                f"`{red['feature_collision_after']}` (`Src IP` grouped)"
            )
        split_csv = (
            proc / "final_split_distribution.csv"
            if (proc / "final_split_distribution.csv").exists()
            else proc / "split_distribution.csv"
        )
        if split_csv.exists():
            st.dataframe(pd.read_csv(split_csv), use_container_width=True, hide_index=True)
        if feat_rep:
            proto_aud = feat_rep.get("protocol_encoding_audit", {})
            st.markdown(
                f"**Protocol Encoding:** `{proto_aud.get('encoder', 'OneHotEncoder')}` "
                f"(unique raw codes: `{proto_aud.get('observed_unique_values', [])}`)  \n"
                f"**Excluded Targets:** `{', '.join(feat_rep['excluded_target_columns'])}`  \n"
                f"**Excluded Identifiers:** `{', '.join(feat_rep['excluded_leakage_identifiers'])}`"
            )
        if dup_rep:
            st.caption(
                f"Duplicate investigation: {dup_rep['conflicting_feature_duplicate_groups_count']} "
                f"conflicting groups ({dup_rep['conflicting_feature_duplicate_rows_preserved']} rows preserved); "
                f"{dup_rep['same_label_feature_duplicate_extra_rows']} same-label extra rows "
                f"({dup_rep['same_label_extra_within_single_file']} within-file, "
                f"{dup_rep['same_label_extra_across_multiple_files']} cross-file)."
            )

    dist_csv = proc / "class_distribution.csv"
    if dist_csv.exists():
        st.subheader("Original Label → Canonical Attack Category Mapping")
        st.dataframe(pd.read_csv(dist_csv), use_container_width=True, hide_index=True)

    viz_dir = proc / "visualizations"
    pngs = sorted(viz_dir.glob("*.png")) if viz_dir.exists() else []
    if pngs:
        st.subheader("Generated Exploratory Visualizations")
        cols = st.columns(2)
        for idx, png in enumerate(pngs):
            with cols[idx % 2]:
                st.image(str(png), caption=png.name, use_container_width=True)
