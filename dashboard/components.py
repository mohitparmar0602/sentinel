"""Reusable UI components for KPI cards, badges, and section headers."""

from __future__ import annotations

import html
import streamlit as st


def render_page_header(title: str, subtitle: str, badge_text: str = "", badge_kind: str = "lime") -> None:
    """Render top frosted-glass header bar with title, subtitle, and optional status pill."""
    badge_html = (
        f'<span class="status-pill pill-{badge_kind}">{html.escape(badge_text)}</span>'
        if badge_text
        else ""
    )
    st.markdown(
        f"""
        <div class="soc-header-bar">
            <div>
                <div class="soc-title">{html.escape(title)}</div>
                <div class="soc-subtitle">{html.escape(subtitle)}</div>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str | int, delta: str = "", accent: str = "lime") -> None:
    """Render a frosted-glass cybersecurity KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card {accent}">
            <div class="kpi-label">{html.escape(str(label))}</div>
            <div class="kpi-value">{html.escape(str(value))}</div>
            <div class="kpi-delta">{html.escape(str(delta))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def severity_badge(severity: str) -> str:
    """Return HTML status pill for a severity string."""
    kind = {
        "Critical": "red",
        "High": "amber",
        "Medium": "amber",
        "Low": "blue",
        "Info": "green",
    }.get(severity, "blue")
    return f'<span class="status-pill pill-{kind}">{html.escape(severity)}</span>'
