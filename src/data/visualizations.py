"""Generate Matplotlib (PNG) and Plotly (HTML) exploratory data visualizations for Phase 2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px

from config.constants import ATTACK_CATEGORIES, CATEGORY_COLORS
from config.settings import get_settings
from src import get_logger

logger = get_logger(__name__)


def _apply_light_mpl_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F6F7F9",
            "axes.edgecolor": "#D5DBE3",
            "axes.labelcolor": "#0D0F12",
            "text.color": "#0D0F12",
            "xtick.color": "#5E6875",
            "ytick.color": "#5E6875",
            "grid.color": "#E2E6EC",
        }
    )


def generate_phase2_visualizations(
    profile: Dict[str, Any],
    dev_df: pd.DataFrame,
    output_dir: Path | None = None,
) -> List[Path]:
    """Generate and save Phase 2 dataset visualizations inside data/processed/visualizations/."""
    settings = get_settings()
    viz_dir = output_dir or (settings.processed_data_dir / "visualizations")
    viz_dir.mkdir(parents=True, exist_ok=True)
    _apply_light_mpl_style()
    saved_files: List[Path] = []

    cat_col = "attack_category" if "attack_category" in dev_df.columns else "target_category"

    # 1. Attack Category Distribution (8 canonical classes)
    cat_counts = profile.get("attack_category_distribution", {})
    ordered_cats = [c for c in ATTACK_CATEGORIES if c in cat_counts]
    ordered_vals = [cat_counts[c] for c in ordered_cats]
    colors_list = [CATEGORY_COLORS.get(c, "#3B82F6") for c in ordered_cats]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(ordered_cats, ordered_vals, color=colors_list)
    ax.set_title("CICIoT2023 Attack Category Distribution (8 Canonical Classes)", fontsize=13, pad=12)
    ax.set_ylabel("Flow Count")
    ax.tick_params(axis="x", rotation=22)
    ax.grid(axis="y", alpha=0.35)
    for bar, val in zip(bars, ordered_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:,}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    p1_png = viz_dir / "01_attack_category_distribution.png"
    fig.savefig(p1_png, dpi=150)
    plt.close(fig)
    saved_files.append(p1_png)

    fig_p1 = px.bar(
        x=ordered_cats,
        y=ordered_vals,
        color=ordered_cats,
        color_discrete_map=CATEGORY_COLORS,
        title="CICIoT2023 Attack Category Distribution (Interactive)",
        labels={"x": "Attack Category", "y": "Flow Count"},
        template="plotly_white",
    )
    p1_html = viz_dir / "01_attack_category_distribution.html"
    fig_p1.write_html(p1_html)
    saved_files.append(p1_html)

    # 2. Original Attack Label Distribution (top 25 raw labels)
    orig_counts = profile.get("original_label_distribution", {})
    top_orig = list(orig_counts.items())[:25]
    if top_orig:
        lbls, cnts = zip(*reversed(top_orig))
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(lbls, cnts, color="#06B6D4")
        ax.set_title("Original CICIoT2023 Attack Label Distribution", fontsize=13, pad=10)
        ax.set_xlabel("Flow Count")
        ax.grid(axis="x", alpha=0.35)
        plt.tight_layout()
        p2_png = viz_dir / "02_original_label_distribution.png"
        fig.savefig(p2_png, dpi=150)
        plt.close(fig)
        saved_files.append(p2_png)

        fig_p2 = px.bar(
            x=list(cnts),
            y=list(lbls),
            orientation="h",
            title="Original CICIoT2023 Label Distribution",
            labels={"x": "Flow Count", "y": "Original Label"},
            template="plotly_white",
        )
        p2_html = viz_dir / "02_original_label_distribution.html"
        fig_p2.write_html(p2_html)
        saved_files.append(p2_html)

    # 3. Missing & Infinite Values Profile
    miss_map = profile.get("missing_values_by_column", {})
    inf_map = profile.get("infinite_values_by_column", {})
    all_issue_cols = sorted(set(miss_map) | set(inf_map))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if all_issue_cols:
        top_cols = all_issue_cols[:15]
        miss_vals = [miss_map.get(c, 0) for c in top_cols]
        inf_vals = [inf_map.get(c, 0) for c in top_cols]
        y_pos = np.arange(len(top_cols))
        ax.barh(y_pos - 0.18, miss_vals, height=0.35, label="Missing (NaN)", color="#F59E0B")
        ax.barh(y_pos + 0.18, inf_vals, height=0.35, label="Infinite (+/-inf)", color="#EF4444")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_cols)
        ax.legend()
        ax.set_title("Missing & Infinite Values by Column (Raw Scan)", fontsize=12)
    else:
        ax.text(
            0.5,
            0.5,
            "Zero Missing or Infinite Cells Detected in Raw Scan",
            ha="center",
            va="center",
            fontsize=12,
            color="#10B981",
        )
        ax.set_axis_off()
    plt.tight_layout()
    p3_png = viz_dir / "03_missing_and_infinite_values.png"
    fig.savefig(p3_png, dpi=150)
    plt.close(fig)
    saved_files.append(p3_png)

    # 4. Key Feature Distributions by Attack Category
    key_feats = [
        c
        for c in ("Flow Duration", "Flow Packets/s", "Flow Bytes/s", "SYN Flag Count")
        if c in dev_df.columns
    ]
    if key_feats:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        for ax, feat in zip(axes.ravel(), key_feats):
            vals = pd.to_numeric(dev_df[feat], errors="coerce").dropna()
            vals = vals[vals >= 0]
            ax.hist(np.log1p(vals), bins=35, color="#3B82F6", edgecolor="#0B1120", alpha=0.88)
            ax.set_title(f"log1p({feat}) Distribution", fontsize=10)
            ax.grid(alpha=0.25)
        for ax in axes.ravel()[len(key_feats):]:
            ax.set_axis_off()
        plt.suptitle("Key Flow Feature Distributions (Cleaned Dev Sample)", fontsize=13)
        plt.tight_layout()
        p4_png = viz_dir / "04_feature_distributions.png"
        fig.savefig(p4_png, dpi=150)
        plt.close(fig)
        saved_files.append(p4_png)

        if "Flow Packets/s" in dev_df.columns and cat_col in dev_df.columns:
            sample_plot = dev_df[[cat_col, "Flow Packets/s"]].dropna().copy()
            sample_plot["log_pps"] = np.log1p(np.clip(sample_plot["Flow Packets/s"], 0, None))
            if len(sample_plot) > 6000:
                sample_plot = sample_plot.sample(n=6000, random_state=42)
            fig_p4 = px.box(
                sample_plot,
                x=cat_col,
                y="log_pps",
                color=cat_col,
                color_discrete_map=CATEGORY_COLORS,
                title="Packet Rate log1p(Flow Packets/s) by Attack Category",
                template="plotly_white",
            )
            p4_html = viz_dir / "04_feature_distributions.html"
            fig_p4.write_html(p4_html)
            saved_files.append(p4_html)

    # 5. Correlation Heatmap across key numerical flow features
    corr_candidates = [
        c
        for c in (
            "Flow Duration",
            "Total Fwd Packet",
            "Total Bwd packets",
            "Flow Bytes/s",
            "Flow Packets/s",
            "Flow IAT Mean",
            "Packet Length Mean",
            "Average Packet Size",
            "SYN Flag Count",
            "ACK Flag Count",
            "RST Flag Count",
            "Down/Up Ratio",
        )
        if c in dev_df.columns
    ]
    if len(corr_candidates) >= 3:
        corr_df = dev_df[corr_candidates].apply(pd.to_numeric, errors="coerce").corr()
        fig, ax = plt.subplots(figsize=(9, 7.5))
        im = ax.imshow(corr_df.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr_candidates)))
        ax.set_yticks(range(len(corr_candidates)))
        ax.set_xticklabels(corr_candidates, rotation=40, ha="right", fontsize=8)
        ax.set_yticklabels(corr_candidates, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("Flow Feature Correlation Heatmap", fontsize=12)
        plt.tight_layout()
        p5_png = viz_dir / "05_correlation_heatmap.png"
        fig.savefig(p5_png, dpi=150)
        plt.close(fig)
        saved_files.append(p5_png)

        fig_p5 = px.imshow(
            corr_df.round(3),
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Flow Feature Correlation Heatmap (Interactive)",
            template="plotly_white",
        )
        p5_html = viz_dir / "05_correlation_heatmap.html"
        fig_p5.write_html(p5_html)
        saved_files.append(p5_html)

    # 6. Numerical Feature Ranges (Min / Mean / Max)
    num_stats = profile.get("numeric_feature_statistics", {})
    range_cols = [c for c in corr_candidates if c in num_stats]
    if range_cols:
        mins = [max(float(num_stats[c]["min"] or 0), 0.0) for c in range_cols]
        means = [max(float(num_stats[c]["mean"] or 0), 0.0) for c in range_cols]
        maxs = [max(float(num_stats[c]["max"] or 0), 0.0) for c in range_cols]
        y_idx = np.arange(len(range_cols))
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.hlines(y=y_idx, xmin=np.log1p(mins), xmax=np.log1p(maxs), color="#3B82F6", linewidth=3, label="Min-Max Range")
        ax.scatter(np.log1p(means), y_idx, color="#10B981", zorder=3, label="Mean")
        ax.set_yticks(y_idx)
        ax.set_yticklabels(range_cols, fontsize=8)
        ax.set_xlabel("log1p(Value)")
        ax.set_title("Numerical Feature Dynamic Ranges (log1p Scale)", fontsize=12)
        ax.legend()
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        p6_png = viz_dir / "06_numeric_feature_ranges.png"
        fig.savefig(p6_png, dpi=150)
        plt.close(fig)
        saved_files.append(p6_png)

    logger.info("Generated %d Phase 2 visualization files in %s", len(saved_files), viz_dir)
    return saved_files
