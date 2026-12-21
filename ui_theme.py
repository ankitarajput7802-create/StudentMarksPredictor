"""
Design System & Reusable UI Components for Student Performance Prediction System.

Follows a minimal, Linear/Vercel/Stripe-inspired SaaS aesthetic:
- Neutral off-white canvas (#FAFAFA), crisp white surfaces (#FFFFFF), 1px borders (#E2E8F0)
- Single electric-blue accent (#2563EB) with high-contrast slate typography
- Inter + JetBrains Mono with tabular numerals for ML metrics
- Lightweight CSS keyframe transitions and micro-interactions
"""

import html
import plotly.graph_objects as go
import streamlit as st

ACCENT = "#2563EB"
ACCENT_SOFT = "#EFF6FF"
BORDER = "#E2E8F0"
TEXT_PRIMARY = "#0F172A"
TEXT_SECONDARY = "#475569"
TEXT_MUTED = "#64748B"


def inject_global_styles() -> None:
    """Inject refined SaaS typography, layout spacing, and micro-interaction CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: #0F172A;
            -webkit-font-smoothing: antialiased;
        }

        /* Hide default Streamlit chrome for a standalone SaaS feel */
        #MainMenu, footer, header, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stHeader"] {
            display: none !important;
            height: 0 !important;
        }

        /* Main container spacing */
        .stMainBlockContainer, .block-container {
            max-width: 1180px !important;
            padding-top: 3.5rem !important;
            padding-bottom: 3rem;
            padding-left: 2rem;
            padding-right: 2rem;
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 1.25rem;
                padding-left: 1rem;
                padding-right: 1rem;
            }
        }

        /* Subtle keyframe animations */
        @keyframes fadeSlideUp {
            from {
                opacity: 0;
                transform: translateY(8px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes strokeDraw {
            from {
                stroke-dashoffset: 339.292;
            }
        }

        @keyframes barGrow {
            from {
                transform: scaleX(0);
            }
            to {
                transform: scaleX(1);
            }
        }

        .anim-fade-1 { animation: fadeSlideUp 0.35s cubic-bezier(0.16, 1, 0.3, 1) both; }
        .anim-fade-2 { animation: fadeSlideUp 0.35s cubic-bezier(0.16, 1, 0.3, 1) 0.06s both; }
        .anim-fade-3 { animation: fadeSlideUp 0.35s cubic-bezier(0.16, 1, 0.3, 1) 0.12s both; }

        /* SaaS Top Header */
        .saas-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1rem;
            padding-bottom: 1.25rem;
            margin-bottom: 1.25rem;
            border-bottom: 1px solid #E2E8F0;
            animation: fadeSlideUp 0.3s cubic-bezier(0.16, 1, 0.3, 1) both;
        }
        .saas-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #2563EB;
            background: #EFF6FF;
            border: 1px solid #DBEAFE;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            margin-bottom: 0.5rem;
        }
        .saas-title {
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: #0F172A;
            margin: 0;
            line-height: 1.2;
        }
        .saas-subtitle {
            font-size: 0.92rem;
            color: #64748B;
            margin: 0.3rem 0 0 0;
            line-height: 1.45;
        }
        .model-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 999px;
            padding: 0.4rem 0.85rem;
            font-size: 0.8rem;
            color: #334155;
            font-variant-numeric: tabular-nums;
            transition: border-color 150ms ease;
        }
        .model-pill:hover {
            border-color: #CBD5E1;
        }
        .status-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #16A34A;
            display: inline-block;
        }
        .mono {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
        }

        /* KPI Cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            transition: border-color 160ms ease, transform 160ms ease;
        }
        .kpi-card:hover {
            border-color: #CBD5E1;
            transform: translateY(-1px);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 500;
            color: #64748B;
            margin: 0 0 0.35rem 0;
        }
        .kpi-value {
            font-size: 1.5rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
            margin: 0;
            line-height: 1.2;
        }
        .kpi-delta {
            font-size: 0.76rem;
            color: #64748B;
            margin-top: 0.3rem;
        }

        /* Section Surface */
        .section-heading {
            font-size: 1.05rem;
            font-weight: 600;
            letter-spacing: -0.015em;
            color: #0F172A;
            margin: 0 0 0.15rem 0;
        }
        .section-caption {
            font-size: 0.85rem;
            color: #64748B;
            margin: 0 0 1rem 0;
        }

        /* Prediction Output Card */
        .pred-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.5rem;
            animation: fadeSlideUp 0.35s cubic-bezier(0.16, 1, 0.3, 1) both;
        }
        .pred-layout {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.25rem;
            flex-wrap: wrap;
        }
        .pred-badge {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }
        .pred-score-num {
            font-size: 2.75rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            line-height: 1;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
            margin: 0;
        }
        .pred-score-denom {
            font-size: 1.1rem;
            font-weight: 500;
            color: #94A3B8;
        }
        .pred-meta {
            font-size: 0.82rem;
            color: #64748B;
            margin-top: 0.55rem;
        }
        .ring-svg circle.ring-progress {
            animation: strokeDraw 0.7s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        }

        /* Recommendation List */
        .rec-list {
            margin: 0.9rem 0 0 0;
            padding: 0;
            list-style: none;
        }
        .rec-item {
            display: flex;
            align-items: flex-start;
            gap: 0.55rem;
            padding: 0.6rem 0.75rem;
            background: #FAFAFA;
            border: 1px solid #F1F5F9;
            border-radius: 8px;
            font-size: 0.86rem;
            color: #334155;
            margin-bottom: 0.45rem;
            line-height: 1.45;
        }
        .rec-bullet {
            color: #2563EB;
            font-weight: 600;
            flex-shrink: 0;
        }

        /* Streamlit Widget Polish */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            padding: 0.25rem;
        }

        .stButton > button, .stDownloadButton > button {
            border-radius: 8px;
            font-weight: 500;
            font-size: 0.875rem;
            border: 1px solid #E2E8F0;
            transition: all 150ms ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: #2563EB;
            color: #2563EB;
            transform: translateY(-1px);
        }
        .stButton > button:active, .stDownloadButton > button:active {
            transform: translateY(0);
        }

        /* Segmented Control Polish */
        div[data-testid="stSegmentedControl"] {
            margin-bottom: 1.25rem;
        }

        /* Footer */
        .saas-footer {
            margin-top: 3rem;
            padding-top: 1.25rem;
            border-top: 1px solid #E2E8F0;
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            font-size: 0.8rem;
            color: #94A3B8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(best_model: str, r2_score: float, mae: float) -> None:
    """Render the minimal SaaS top header with active model status pill."""
    st.markdown(
        f"""
        <div class="saas-header">
            <div>
                <div class="saas-eyebrow">Academic Intelligence</div>
                <h1 class="saas-title">Student Performance Prediction</h1>
                <p class="saas-subtitle">
                    Predict final exam outcomes from study habits, attendance, and learning support.
                </p>
            </div>
            <div class="model-pill" title="Active production regression pipeline">
                <span class="status-dot"></span>
                <span><strong>{html.escape(best_model)}</strong></span>
                <span style="color:#CBD5E1;">|</span>
                <span class="mono">R² {r2_score:.3f}</span>
                <span style="color:#CBD5E1;">·</span>
                <span class="mono">MAE ±{mae:.2f}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", delay_class: str = "anim-fade-1") -> None:
    """Render a clean bordered KPI card with tabular numerals."""
    delta_html = f'<div class="kpi-delta">{html.escape(delta)}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card {delay_class}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_card(
    score: float,
    tier_label: str,
    tier_color: str,
    badge_bg: str,
    cohort_avg: float,
    mae: float,
    recommendations: list[str],
) -> None:
    """Render the prominent prediction result card with an animated SVG ring."""
    radius = 54
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1 - max(0.0, min(100.0, score)) / 100.0)
    diff = score - cohort_avg
    diff_str = f"+{diff:.1f}" if diff >= 0 else f"{diff:.1f}"

    recs_html = "".join(
        f'<li class="rec-item"><span class="rec-bullet">→</span><span>{html.escape(tip)}</span></li>'
        for tip in recommendations
    )

    st.markdown(
        f"""
        <div class="pred-card">
            <div class="pred-layout">
                <div>
                    <span class="pred-badge" style="color:{tier_color}; background:{badge_bg};">
                        {html.escape(tier_label)}
                    </span>
                    <div class="pred-score-num">
                        {score:.1f} <span class="pred-score-denom">/ 100</span>
                    </div>
                    <div class="pred-meta">
                        <span class="mono">{diff_str} pts</span> vs. cohort average ({cohort_avg:.1f})
                        &nbsp;·&nbsp; Expected range: <span class="mono">{max(0, score - mae):.1f}–{min(100, score + mae):.1f}</span>
                    </div>
                </div>
                <svg class="ring-svg" width="132" height="132" viewBox="0 0 132 132" aria-label="Predicted score ring">
                    <circle cx="66" cy="66" r="{radius}" fill="none" stroke="#F1F5F9" stroke-width="10"/>
                    <circle class="ring-progress" cx="66" cy="66" r="{radius}" fill="none"
                        stroke="{tier_color}" stroke-width="10" stroke-linecap="round"
                        stroke-dasharray="{circumference:.3f}" stroke-dashoffset="{offset:.3f}"
                        transform="rotate(-90 66 66)"/>
                    <text x="66" y="64" text-anchor="middle" dominant-baseline="central"
                        font-family="Inter, sans-serif" font-size="22" font-weight="700" fill="#0F172A">
                        {score:.0f}%
                    </text>
                    <text x="66" y="84" text-anchor="middle" font-family="Inter, sans-serif"
                        font-size="10" font-weight="500" fill="#64748B">
                        SCORE
                    </text>
                </svg>
            </div>
            <div style="margin-top:1.15rem; padding-top:1rem; border-top:1px solid #F1F5F9;">
                <div style="font-size:0.8rem; font-weight:600; color:#475569; text-transform:uppercase; letter-spacing:0.04em;">
                    Actionable Recommendations
                </div>
                <ul class="rec-list">{recs_html}</ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_chart(fig: go.Figure, height: int = 340) -> go.Figure:
    """Apply consistent minimal SaaS styling to any Plotly figure."""
    fig.update_layout(
        font=dict(family="Inter, -apple-system, sans-serif", color="#334155", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(t=44, b=24, l=24, r=16),
        title_font=dict(size=14, color="#0F172A"),
        xaxis=dict(gridcolor="#F1F5F9", zerolinecolor="#E2E8F0", showline=False),
        yaxis=dict(gridcolor="#F1F5F9", zerolinecolor="#E2E8F0", showline=False),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11),
        ),
    )
    return fig


def render_footer() -> None:
    """Render a minimal SaaS footer."""
    st.markdown(
        """
        <div class="saas-footer">
            <span>Student Performance Prediction System</span>
            <span>Scikit-learn · Pandas · Plotly · Streamlit</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
