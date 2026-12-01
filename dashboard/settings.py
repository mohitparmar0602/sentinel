"""Page 8 — Settings, Detection Thresholds, Database Info, and Audit Logs."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import psutil
import streamlit as st

from config.settings import get_settings
from dashboard.components import render_page_header
from src.database.connection import get_db_session
from src.database.repository import get_setting, set_setting
from src.security.audit_logger import get_recent_audit_logs, log_audit_event
from src.services.report_service import format_report_timestamps


def render_settings_page() -> None:
    """Render administrator profile, detection thresholds, notifications, DB info, and audit logs."""
    settings = get_settings()
    render_page_header(
        "Settings & Security Administration",
        "Detection thresholds, model routing, notification preferences, database health, and audit trail",
    )

    admin_user = st.session_state.get("admin_username", "admin")
    admin_role = st.session_state.get("admin_role", "Lead Security Administrator")

    with get_db_session(settings.database_url) as session:
        cur_conf = float(get_setting(session, "classifier_confidence_threshold", "0.60"))
        cur_gate = float(get_setting(session, "attack_probability_gate", "0.85"))
        cur_anom = float(get_setting(session, "anomaly_score_threshold", "0.80"))
        cur_crit = float(get_setting(session, "hybrid_critical_threshold", "0.80"))
        cur_clf = get_setting(session, "active_classifier", "auto")
        cur_email = get_setting(session, "email_notifications_enabled", "false") == "true"
        cur_recip = get_setting(session, "notification_recipient", "soc-admin@iotsentinel.local")

    col_cfg, col_sys = st.columns([1.2, 1.0])

    with col_cfg:
        st.subheader("Hybrid Detection & Notification Configuration")
        with st.form("settings_form"):
            clf_choice = st.selectbox(
                "Preferred Supervised Classifier",
                ["auto", "random_forest", "xgboost"],
                index=["auto", "random_forest", "xgboost"].index(cur_clf)
                if cur_clf in {"auto", "random_forest", "xgboost"}
                else 0,
            )
            conf_th = st.slider("Classifier Confidence Threshold", 0.30, 0.95, cur_conf, 0.05)
            atk_gate = st.slider("Attack Probability Escalation Gate (1 - P(Benign))", 0.50, 0.95, cur_gate, 0.05)
            anom_th = st.slider("Isolation Forest Anomaly Threshold", 0.30, 0.95, cur_anom, 0.05)
            crit_th = st.slider("Critical Hybrid Score Threshold", 0.50, 0.95, cur_crit, 0.05)
            email_on = st.checkbox("Enable Smart Critical Alert Notifications", value=cur_email)
            recipient = st.text_input("Notification Recipient Email", value=cur_recip)
            submitted = st.form_submit_button("Save Configuration", type="primary")

        if submitted:
            with get_db_session(settings.database_url) as session:
                set_setting(session, "active_classifier", clf_choice, updated_by=admin_user)
                set_setting(session, "classifier_confidence_threshold", f"{conf_th:.2f}", updated_by=admin_user)
                set_setting(session, "attack_probability_gate", f"{atk_gate:.2f}", updated_by=admin_user)
                set_setting(session, "anomaly_score_threshold", f"{anom_th:.2f}", updated_by=admin_user)
                set_setting(session, "hybrid_critical_threshold", f"{crit_th:.2f}", updated_by=admin_user)
                set_setting(session, "email_notifications_enabled", "true" if email_on else "false", updated_by=admin_user)
                set_setting(session, "notification_recipient", recipient.strip(), updated_by=admin_user)
                log_audit_event(
                    session,
                    actor=admin_user,
                    action="SYSTEM_SETTINGS_UPDATED",
                    target_type="settings",
                    details=f"clf={clf_choice}, conf={conf_th:.2f}, gate={atk_gate:.2f}, anom={anom_th:.2f}, crit={crit_th:.2f}",
                )
            st.cache_resource.clear()
            st.success("Configuration persisted to SQLite and audit trail updated.")

    with col_sys:
        st.subheader("Administrator & Platform Status")
        db_file = Path(settings.data_dir / "iot_sentinel.db")
        db_size_kb = (db_file.stat().st_size / 1024.0) if db_file.exists() else 0.0
        proc_rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        db_mode = (
            f"Local SQLite ({db_size_kb:.1f} KB — Ephemeral on Cloud)"
            if settings.is_ephemeral_sqlite
            else "External Persistent Database"
        )
        host_mode = "Cloud Container" if settings.is_cloud_hosted else "Local Host"
        st.markdown(
            f"""
            <div class="panel-box">
                <strong>Signed-in Administrator:</strong> {admin_user}<br/>
                <strong>Role:</strong> {admin_role}<br/>
                <strong>Environment / Runtime:</strong> {settings.app_env} ({host_mode})<br/>
                <strong>Database Backend:</strong> {db_mode}<br/>
                <strong>Process Memory (RSS):</strong> {proc_rss_mb:.1f} MB (`st.cache_resource` active)<br/>
                <strong>Models Directory:</strong> <span class="mono">{settings.models_dir.name}/</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("Application Audit Trail")
    with get_db_session(settings.database_url) as session:
        logs = get_recent_audit_logs(session, limit=100)

    if logs:
        tz_name = getattr(settings, "app_timezone", "Asia/Kolkata")
        tz_abbr = format_report_timestamps(timezone_name=tz_name)["tz_abbr"]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        f"Timestamp ({tz_abbr})": format_report_timestamps(lg.timestamp, tz_name)["local_iso"] if lg.timestamp else "",
                        "Actor": lg.actor,
                        "Action": lg.action,
                        "Target": f"{lg.target_type}:{lg.target_id}",
                        "Details": lg.details,
                    }
                    for lg in logs
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No audit events recorded yet.")
