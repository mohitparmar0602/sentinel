"""Page 5 — AI Model Insights, Real Metrics, Confusion Matrix, and Ablation Study."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config.settings import get_settings
from dashboard.components import render_kpi_card, render_page_header
from dashboard.styles import style_plotly_fig
from src.database.connection import get_db_session
from src.database.repository import list_model_versions


def render_model_insights_page() -> None:
    """Display real training/test evaluation metrics, ablation study, and model comparison."""
    settings = get_settings()
    report_path = settings.models_dir / "evaluation_report.json"

    render_page_header(
        "AI Model Insights & Evaluation",
        "Measured test-set metrics from CICIoT2023 chronological split — zero fabricated benchmarks",
        badge_text="Live Evaluation Artifacts",
        badge_kind="green",
    )

    if not report_path.exists():
        st.error(
            "No evaluation report found at `models/evaluation_report.json`. "
            "Run `python -m src.training.evaluate` to train and evaluate the models."
        )
        return

    report = json.loads(report_path.read_text(encoding="utf-8"))
    ds = report["dataset"]
    rf = report["models"]["random_forest"]
    xgb = report["models"]["xgboost"]
    iso = report["isolation_forest"]
    rec = report["recommended_classifier"]

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Best Model", "Random Forest" if rec == "random_forest" else "XGBoost", "By Macro-F1", "green")
    with c2:
        render_kpi_card("RF Acc / F1", f"{rf['accuracy']:.1%}", f"Macro F1: {rf['macro_f1']:.3f}", "blue")
    with c3:
        render_kpi_card("XGB Acc / F1", f"{xgb['accuracy']:.1%}", f"Macro F1: {xgb['macro_f1']:.3f}", "cyan")
    with c4:
        render_kpi_card("RF Benign FPR", f"{rf['false_positive_rate']:.2%}", f"XGB FPR: {xgb['false_positive_rate']:.2%}", "amber")
    with c5:
        render_kpi_card(
            "Test Flows",
            f"{ds['test_rows']:,}",
            f"Train: {ds['train_rows']:,}",
            "blue",
        )

    st.caption(
        f"Dataset: **{ds['source']}** | Split: **{ds['split_strategy']}** | "
        f"Tuned thresholds: attack_prob >= {report['tuned_thresholds'].get('attack_probability_gate', 0.85)}, "
        f"anomaly >= {report['tuned_thresholds']['anomaly_threshold']} | "
        f"Generated: {report['generated_at']}"
    )

    # Model & Ablation Comparison Table
    st.subheader("Model & Ablation Comparison (Untouched Test Split)")
    ablation = report.get("ablation", {})
    comp_rows = []
    label_map = {
        "random_forest_only": "1. Random Forest Alone",
        "xgboost_only": "2. XGBoost Alone",
        "isolation_forest_only": "3. Isolation Forest Alone (Binary Anomaly)",
        "random_forest_plus_isolation_forest": "Random Forest + Isolation Forest",
        "hybrid_rf_if_rules": "4. Hybrid Engine (RF + IF + Rules)",
        "hybrid_xgb_if_rules": "5. Hybrid Engine (XGBoost + IF + Rules)",
    }
    for key, pretty in label_map.items():
        m = ablation.get(key)
        if not m:
            continue
        comp_rows.append(
            {
                "Configuration": pretty,
                "Accuracy": m.get("accuracy"),
                "Macro Precision": m.get("macro_precision"),
                "Macro Recall": m.get("macro_recall"),
                "Macro F1": m.get("macro_f1"),
                "Weighted F1": m.get("weighted_f1"),
                "Binary Recall (ADR)": m.get("binary_recall"),
                "False Positive Rate": m.get("false_positive_rate"),
                "Avg Latency (ms/flow)": m.get("avg_inference_ms"),
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    col_cm, col_fi = st.columns(2)

    with col_cm:
        st.subheader("Confusion Matrix")
        model_choice = st.radio(
            "Select classifier confusion matrix",
            ["Random Forest", "XGBoost"],
            horizontal=True,
        )
        chosen_m = rf if model_choice == "Random Forest" else xgb
        cm = chosen_m["confusion_matrix"]
        classes = chosen_m["class_names"]
        fig_cm = px.imshow(
            cm,
            x=classes,
            y=classes,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted", y="Actual", color="Flows"),
        )
        fig_cm.update_coloraxes(colorbar_tickformat=",d")
        styled_cm = style_plotly_fig(fig_cm, height=450)
        styled_cm.update_layout(margin=dict(l=30, r=82, t=42, b=40))
        st.plotly_chart(styled_cm, use_container_width=True)

    with col_fi:
        st.subheader("Top Feature Importances")
        fi_choice = st.radio(
            "Select classifier feature importance",
            ["Random Forest", "XGBoost"],
            horizontal=True,
            key="fi_radio",
        )
        fi_key = "random_forest" if fi_choice == "Random Forest" else "xgboost"
        fi_df = pd.DataFrame(report["feature_importance"][fi_key]).iloc[::-1]
        fig_fi = px.bar(
            fi_df,
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Teal",
            labels={"importance": "Importance", "feature": ""},
        )
        fig_fi.update_coloraxes(showscale=False)
        styled_fi = style_plotly_fig(fig_fi, height=450)
        styled_fi.update_layout(margin=dict(l=150, r=24, t=42, b=40))
        st.plotly_chart(styled_fi, use_container_width=True)

    st.subheader("Per-Class Precision, Recall & F1-Score")
    pc_tab_rf, pc_tab_xgb = st.tabs(["Random Forest Per-Class", "XGBoost Per-Class"])
    for tab, metrics_obj in ((pc_tab_rf, rf), (pc_tab_xgb, xgb)):
        with tab:
            pc_rows = [
                {"Category": cls, **vals} for cls, vals in metrics_obj["per_class"].items()
            ]
            pc_df = pd.DataFrame(pc_rows)
            st.dataframe(pc_df, use_container_width=True, hide_index=True)

    st.subheader("Anomaly Baseline & Resource Footprint")
    r1, r2, r3, r4 = st.columns(4)
    sys_res = report.get("system_resources", {})
    with r1:
        render_kpi_card("IF Benign Train Size", f"{iso['benign_train_samples']:,}", "Trained on Benign only", "green")
    with r2:
        render_kpi_card("IF Attack Flag Rate", f"{iso['attack_flagged_rate_test']:.1%}", f"Benign flag rate: {iso['benign_flagged_rate_test']:.1%}", "cyan")
    with r3:
        render_kpi_card("RF Train / Inference", f"{rf['training_time_sec']:.2f}s", f"{rf['avg_inference_ms']:.4f} ms/flow", "blue")
    with r4:
        render_kpi_card("Process Memory / CPU", f"{sys_res.get('memory_after_mb', 0):.0f} MB", f"CPU snapshot: {sys_res.get('cpu_percent', 0)}%", "amber")

    st.subheader("Validation FPR vs Attack Detection Trade-off & Artifact Integrity")
    sweep = report.get("threshold_tradeoff_validation", [])
    if sweep:
        st.dataframe(pd.DataFrame(sweep), use_container_width=True, hide_index=True)

    hashes = report.get("artifact_sha256", {})
    versions_map = report.get("model_versions", {})
    if hashes:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Artifact": k,
                        "Version": versions_map.get(k, "—"),
                        "SHA-256": v,
                    }
                    for k, v in hashes.items()
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    with get_db_session(settings.database_url) as session:
        versions = list_model_versions(session)
    if versions:
        st.subheader("Registered Model Versions (SQLite)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Model": v.model_name,
                        "Version": v.version,
                        "Algorithm": v.algorithm,
                        "Trained (UTC)": v.trained_at.strftime("%Y-%m-%d %H:%M") if v.trained_at else "",
                        "Accuracy": round(v.accuracy, 4),
                        "Macro F1": round(v.macro_f1, 4),
                        "FPR": round(v.false_positive_rate, 4),
                        "Active": v.is_active,
                    }
                    for v in versions
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
