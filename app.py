"""IoT Sentinel AI — Streamlit Security Operations Dashboard Entry Point."""

from __future__ import annotations

import streamlit as st

from config.constants import APP_SUBTITLE, APP_TITLE, APP_VERSION
from config.settings import get_settings
from dashboard.dataset_overview import render_dataset_overview_page
from dashboard.devices import render_devices_page
from dashboard.investigations import render_investigations_page
from dashboard.model_insights import render_model_insights_page
from dashboard.network_monitor import render_network_monitor_page
from dashboard.overview import render_overview_page
from dashboard.reports import render_reports_page
from dashboard.settings import render_settings_page
from dashboard.styles import inject_global_styles
from src.database.connection import get_db_session, init_db
from src.database.repository import seed_default_settings
from src.security.audit_logger import log_audit_event
from src.security.authentication import authenticate_admin, ensure_default_admin

st.set_page_config(
    page_title=f"{APP_TITLE} — SOC Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _bootstrap_platform() -> None:
    """Ensure SQLite schema, default admin, and baseline settings are initialized."""
    settings = get_settings()
    init_db(settings.database_url)
    with get_db_session(settings.database_url) as session:
        ensure_default_admin(session)
        seed_default_settings(session)


def _render_login_screen() -> None:
    """Render administrator login gate."""
    settings = get_settings()
    st.markdown("<br/>", unsafe_allow_html=True)
    _, center, _ = st.columns([1, 1.3, 1])
    with center:
        st.markdown(
            f"""
            <div class="panel-box" style="text-align:center;border-top:3px solid #D9FA2E;">
                <span class="status-pill pill-lime" style="margin-bottom:8px;">SOC PLATFORM</span>
                <h2 style="margin:6px 0 4px 0;color:#0D0F12;">{APP_TITLE}</h2>
                <p style="color:#5E6875;font-size:0.9rem;margin:0;">{APP_SUBTITLE}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        is_prod = getattr(
            settings,
            "is_production",
            str(getattr(settings, "app_env", "")).strip().lower() in {"production", "prod"},
        )
        with st.form("admin_login_form"):
            username = st.text_input(
                "Administrator Username",
                value="" if is_prod else settings.admin_username,
            )
            password = st.text_input("Password", type="password", value="")
            submitted = st.form_submit_button("Sign In to SOC Console", type="primary", use_container_width=True)

        if not is_prod:
            st.caption(
                "Local development mode active. Use the administrator credentials configured in your local `.env`."
            )

        if submitted:
            with get_db_session(settings.database_url) as session:
                admin = authenticate_admin(session, username, password)
                if admin is not None:
                    log_audit_event(
                        session,
                        actor=admin.username,
                        action="ADMIN_LOGIN_SUCCESS",
                        target_type="session",
                    )
                    st.session_state["authenticated"] = True
                    st.session_state["admin_username"] = admin.username
                    st.session_state["admin_role"] = admin.role
                    st.rerun()
                else:
                    log_audit_event(
                        session,
                        actor=username or "unknown",
                        action="ADMIN_LOGIN_FAILED",
                        target_type="session",
                    )
                    st.error("Invalid administrator credentials.")


def main() -> None:
    """Main Streamlit application router."""
    inject_global_styles()
    _bootstrap_platform()

    if not st.session_state.get("authenticated", False):
        _render_login_screen()
        return

    with st.sidebar:
        st.markdown(f"### 🛡️ {APP_TITLE}")
        st.caption(f"v{APP_VERSION} · Hybrid IoT IDS")
        st.divider()

        pages = {
            "Overview Dashboard": render_overview_page,
            "Dataset Overview": render_dataset_overview_page,
            "Live Network Monitoring": render_network_monitor_page,
            "IoT Device Inventory": render_devices_page,
            "Threat Detection Centre": render_threat_detection_page_wrapper(),
            "AI Model Insights": render_model_insights_page,
            "Alert Investigation": render_investigations_page,
            "Reports & Analytics": render_reports_page,
            "Settings & Security": render_settings_page,
        }
        selected_page = st.radio("Navigation", list(pages.keys()), label_visibility="collapsed")

        st.divider()
        settings = get_settings()
        storage_lbl = "Demo SQLite (Ephemeral)" if settings.is_ephemeral_sqlite else "External Persistent DB"
        st.caption(f"Operator: **{st.session_state.get('admin_username', 'admin')}**")
        st.caption(f"Mode: **{st.session_state.get('monitoring_mode', 'Idle')}**")
        st.caption(f"Storage: **{storage_lbl}**")
        if st.button("Sign Out", use_container_width=True):
            st.session_state["authenticated"] = False
            st.rerun()

    pages[selected_page]()


def render_threat_detection_page_wrapper():
    from dashboard.threat_detection import render_threat_detection_page

    return render_threat_detection_page


if __name__ == "__main__":
    main()
