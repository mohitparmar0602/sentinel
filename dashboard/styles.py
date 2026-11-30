"""Custom CSS and Plotly theme helpers: Light Ground, Ink, Slate, Mist, Signal Lime + Frosted Glass."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

# Explicit light-mode palette constants so hot-reloads never inherit stale cached dark tokens
LIME = "#D9FA2E"
GROUND = "#F6F7F9"
MIST_SURFACE = "#ECEFF3"
INK = "#0D0F12"
SLATE = "#525D6A"
DEEP_SLATE = "#363E49"
GLASS_BG = "rgba(255, 255, 255, 0.76)"
GLASS_BORDER = "rgba(13, 15, 18, 0.10)"


def inject_global_styles() -> None:
    """Apply light frosted-glass Signal Lime + Ink + Slate + Mist + White CSS across Streamlit."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        html, body, .stApp, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {INK};
        }}

        /* Force quiet White/Mist canvas with subtle ambient depth for light glass refraction */
        .stApp {{
            background-color: {GROUND} !important;
            background-image:
                radial-gradient(circle at 10% 8%, rgba(217, 250, 46, 0.24) 0%, transparent 32%),
                radial-gradient(circle at 90% 14%, rgba(139, 149, 161, 0.16) 0%, transparent 34%),
                radial-gradient(circle at 55% 92%, rgba(221, 225, 230, 0.45) 0%, transparent 42%) !important;
            background-attachment: fixed !important;
            color: {INK} !important;
        }}

        .stMainBlockContainer,
        div[data-testid="stAppViewBlockContainer"],
        .block-container {{
            max-width: 100% !important;
            padding-left: 1.6rem !important;
            padding-right: 1.6rem !important;
            padding-top: 2.2rem !important;
        }}

        /* Transparent frosted glass top toolbar */
        header[data-testid="stHeader"] {{
            background: rgba(246, 247, 249, 0.72) !important;
            backdrop-filter: blur(16px) !important;
            -webkit-backdrop-filter: blur(16px) !important;
            border-bottom: 1px solid {GLASS_BORDER} !important;
        }}

        /* Ensure all standard Streamlit headings, markdown, labels, captions, and radios stay Ink */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp label, .stApp [data-testid="stWidgetLabel"] p,
        .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stMarkdownContainer"] li,
        .stApp [data-testid="stCaptionContainer"] {{
            color: {INK};
        }}
        .stApp [data-testid="stCaptionContainer"] {{
            color: {SLATE} !important;
        }}

        /* Frosted Light Glass Sidebar */
        section[data-testid="stSidebar"] {{
            background: rgba(255, 255, 255, 0.80) !important;
            backdrop-filter: blur(22px) saturate(160%) !important;
            -webkit-backdrop-filter: blur(22px) saturate(160%) !important;
            border-right: 1px solid {GLASS_BORDER} !important;
        }}
        section[data-testid="stSidebar"] * {{
            color: {INK};
        }}

        /* Active sidebar nav item in solid Signal Lime block with Ink text */
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            border-radius: 10px;
            padding: 6px 10px;
            margin-bottom: 3px;
            transition: background 0.15s ease, border-color 0.15s ease;
            border: 1px solid transparent;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background: rgba(13, 15, 18, 0.05);
            border-color: rgba(13, 15, 18, 0.08);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background: {LIME} !important;
            border-color: rgba(13, 15, 18, 0.14) !important;
            box-shadow: 0 4px 14px rgba(217, 250, 46, 0.35);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
            color: {INK} !important;
            font-weight: 700 !important;
        }}

        /* Primary CTA buttons & Form Submit buttons -> Signal Lime block with bold Ink text */
        button[kind="primary"],
        div.stButton > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] button,
        button[data-testid="stBaseButton-primaryFormSubmit"],
        button[data-testid="stBaseButton-primary"] {{
            background-color: {LIME} !important;
            color: {INK} !important;
            border: 1px solid rgba(13, 15, 18, 0.16) !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
            box-shadow: 0 4px 14px rgba(217, 250, 46, 0.30);
        }}
        button[kind="primary"] p,
        div[data-testid="stFormSubmitButton"] button p,
        button[data-testid="stBaseButton-primaryFormSubmit"] p,
        button[data-testid="stBaseButton-primary"] p {{
            color: {INK} !important;
            font-weight: 700 !important;
        }}
        button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] button:hover {{
            filter: brightness(0.95);
        }}

        /* Secondary & Download buttons -> frosted light glass */
        button[kind="secondary"],
        div.stButton > button:not([kind="primary"]),
        div[data-testid="stDownloadButton"] button,
        button[data-testid="stBaseButton-secondary"] {{
            background: rgba(255, 255, 255, 0.85) !important;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            color: {INK} !important;
            border: 1px solid {GLASS_BORDER} !important;
            border-radius: 10px !important;
        }}
        button[data-testid="stBaseButton-secondary"] p {{
            color: {INK} !important;
        }}

        /* File uploader dropzone contrast */
        section[data-testid="stFileUploaderDropzone"] {{
            background: rgba(255, 255, 255, 0.86) !important;
            border: 1px dashed rgba(13, 15, 18, 0.22) !important;
            border-radius: 12px !important;
            color: {INK} !important;
        }}
        section[data-testid="stFileUploaderDropzone"] * {{
            color: {INK} !important;
        }}

        /* Frosted Light Glass Header Bar */
        .soc-header-bar {{
            background: {GLASS_BG};
            backdrop-filter: blur(20px) saturate(165%);
            -webkit-backdrop-filter: blur(20px) saturate(165%);
            border: 1px solid {GLASS_BORDER};
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.92), 0 10px 30px rgba(13, 15, 18, 0.06);
            border-radius: 14px;
            padding: 18px 22px;
            margin-bottom: 18px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
        }}

        .soc-title {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {INK};
            margin: 0;
            letter-spacing: -0.02em;
        }}

        .soc-subtitle {{
            font-size: 0.85rem;
            color: {SLATE};
            margin-top: 3px;
        }}

        /* Frosted Light Glass KPI Cards (prevent mid-word wrapping) */
        .kpi-card {{
            background: {GLASS_BG};
            backdrop-filter: blur(20px) saturate(165%);
            -webkit-backdrop-filter: blur(20px) saturate(165%);
            border: 1px solid {GLASS_BORDER};
            border-top: 3px solid {LIME};
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.92), 0 8px 24px rgba(13, 15, 18, 0.05);
            border-radius: 14px;
            padding: 12px 13px;
            margin-bottom: 10px;
            min-height: 104px;
            overflow: hidden;
        }}

        .kpi-card.lime {{ border-top-color: {LIME}; border-top-width: 4px; background: rgba(249, 253, 224, 0.85); }}
        .kpi-card.green {{ border-top-color: #059669; }}
        .kpi-card.amber {{ border-top-color: #D97706; }}
        .kpi-card.red {{ border-top-color: #DC2626; border-top-width: 4px; background: rgba(254, 242, 242, 0.88); }}
        .kpi-card.cyan {{ border-top-color: #0891B2; }}
        .kpi-card.blue {{ border-top-color: #2563EB; }}

        .kpi-label {{
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            color: {SLATE};
            word-break: normal;
            hyphens: none;
            white-space: normal;
            line-height: 1.25;
        }}

        .kpi-value {{
            font-size: clamp(1.15rem, 1.55vw, 1.55rem);
            font-weight: 800;
            letter-spacing: -0.02em;
            color: {INK};
            margin: 6px 0 4px 0;
            line-height: 1.12;
            white-space: normal;
            word-break: normal;
            overflow-wrap: break-word;
        }}

        .kpi-delta {{
            font-size: 0.74rem;
            color: {DEEP_SLATE};
            line-height: 1.25;
        }}

        /* Frosted Light Glass Panels & Containers */
        .panel-box {{
            background: {GLASS_BG};
            backdrop-filter: blur(20px) saturate(165%);
            -webkit-backdrop-filter: blur(20px) saturate(165%);
            border: 1px solid {GLASS_BORDER};
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.92), 0 8px 24px rgba(13, 15, 18, 0.05);
            border-radius: 14px;
            padding: 16px 18px;
            margin-bottom: 14px;
            color: {INK};
        }}

        /* Glass framing for Plotly charts and Forms (keep DataFrames full-width without inner clipping) */
        div[data-testid="stPlotlyChart"],
        div[data-testid="stForm"] {{
            background: rgba(255, 255, 255, 0.78);
            backdrop-filter: blur(18px) saturate(155%);
            -webkit-backdrop-filter: blur(18px) saturate(155%);
            border: 1px solid {GLASS_BORDER};
            border-radius: 14px;
            padding: 12px;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.85), 0 6px 20px rgba(13, 15, 18, 0.04);
        }}

        div[data-testid="stDataFrame"] {{
            background: rgba(255, 255, 255, 0.86);
            border: 1px solid {GLASS_BORDER};
            border-radius: 12px;
            overflow: hidden;
        }}

        /* Tabs styled with quiet Slate and bold Ink + Lime indicator */
        button[data-baseweb="tab"] {{
            color: {SLATE} !important;
            font-weight: 500 !important;
        }}
        button[data-baseweb="tab"] p {{
            color: inherit !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {INK} !important;
            font-weight: 700 !important;
            background: rgba(217, 250, 46, 0.30) !important;
            border-radius: 8px 8px 0 0 !important;
        }}

        .status-pill {{
            display: inline-block;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            white-space: nowrap;
        }}

        .pill-lime {{
            background: {LIME};
            color: {INK};
            border: 1px solid rgba(13, 15, 18, 0.16);
        }}

        .pill-green {{
            background: rgba(5, 150, 105, 0.12);
            color: #065F46;
            border: 1px solid rgba(5, 150, 105, 0.28);
        }}

        .pill-amber {{
            background: rgba(217, 119, 6, 0.12);
            color: #92400E;
            border: 1px solid rgba(217, 119, 6, 0.30);
        }}

        .pill-red {{
            background: rgba(220, 38, 38, 0.12);
            color: #991B1B;
            border: 1px solid rgba(220, 38, 38, 0.30);
        }}

        .pill-blue {{
            background: rgba(13, 15, 18, 0.07);
            color: {INK};
            border: 1px solid rgba(13, 15, 18, 0.14);
        }}

        .mono {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.85em;
            color: {DEEP_SLATE};
            background: rgba(13, 15, 18, 0.05);
            padding: 1px 5px;
            border-radius: 4px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply consistent light-glass Ink/Slate/Mist styling with non-overlapping legends and margins."""
    has_title = bool(getattr(fig.layout.title, "text", None))
    top_margin = 82 if has_title else 48
    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=INK, size=12),
        title=dict(
            y=0.97,
            x=0.01,
            xanchor="left",
            yanchor="top",
            font=dict(color=INK, size=13),
        ),
        margin=dict(l=24, r=56, t=top_margin, b=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            title_text="",
            bgcolor="rgba(255, 255, 255, 0.78)",
            bordercolor="rgba(13, 15, 18, 0.10)",
            borderwidth=1,
            font=dict(color=INK, size=11),
        ),
        xaxis=dict(
            automargin=True,
            tickfont=dict(color=SLATE, size=11),
            title_font=dict(color=INK, size=11),
            gridcolor="rgba(13, 15, 18, 0.07)",
            zerolinecolor="rgba(13, 15, 18, 0.14)",
        ),
        yaxis=dict(
            automargin=True,
            tickfont=dict(color=SLATE, size=11),
            title_font=dict(color=INK, size=11),
            gridcolor="rgba(13, 15, 18, 0.07)",
            zerolinecolor="rgba(13, 15, 18, 0.14)",
        ),
    )
    fig.update_coloraxes(
        colorbar=dict(
            thickness=12,
            len=0.80,
            x=1.02,
            xpad=6,
            tickfont=dict(color=SLATE, size=10),
            title_font=dict(color=INK, size=11),
        )
    )
    return fig
