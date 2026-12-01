"""
Reusable UI Components and Styling Utilities for Dermatology Assistant Streamlit App.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
import streamlit as st
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_NAMES, CLASS_DESCRIPTIONS, MEDICAL_DISCLAIMER


def load_custom_css():
    """Inject custom CSS styling from assets/style.css."""
    css_path = PROJECT_ROOT / "assets" / "style.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def render_header(
    title: str = "Dermatology Assistant",
    subtitle: str = "Deep Learning Skin Lesion Screening & Risk Referral System",
    badge_text: str = "AI2002 Academic Prototype | Fall 2026",
):
    """Render medical hero banner with professional typography and branding."""
    st.markdown(
        f"""
        <div class="medical-hero">
            <span class="badge-tag badge-routine" style="margin-bottom: 0.75rem; background-color: rgba(255,255,255,0.2); color: #ffffff;">
                {badge_text}
            </span>
            <h1>🩺 {title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer():
    """Render mandatory educational and clinical safety disclaimer."""
    st.markdown(
        f"""
        <div class="disclaimer-banner">
            <strong>⚠️ MANDATORY MEDICAL & EDUCATIONAL DISCLAIMER:</strong><br>
            {MEDICAL_DISCLAIMER}
            <br><br>
            <em>This tool is an experimental academic prototype developed under AI2002 (Artificial Intelligence) at FAST-NUCES. 
            It is <strong>NOT</strong> an FDA/CE-cleared diagnostic device. Automated classifications must never replace direct 
            clinical examination and biopsy by a board-certified dermatologist.</em>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_chart(breakdown: List[Dict[str, Any]]):
    """
    Render an interactive Plotly horizontal bar chart of all 7 class probabilities.
    Colors dynamically reflect high-priority vs routine risk tiers.
    """
    # Reverse so top probability appears at the top of the chart
    sorted_items = list(reversed(breakdown))
    categories = [f"{item['code']} ({item['medical_name'][:24]})" for item in sorted_items]
    percentages = [item["percentage"] for item in sorted_items]
    
    # Color scheme: Red/Coral for High Priority, Teal for Routine, Grey for low
    bar_colors = []
    for item in sorted_items:
        if item["is_high_priority"]:
            bar_colors.append("#ef4444")  # Coral Red for High Priority (MEL, BCC, AKIEC)
        else:
            bar_colors.append("#0d9488")  # Medical Teal for Routine (NV, BKL, DF, VASC)

    fig = go.Figure(
        go.Bar(
            x=percentages,
            y=categories,
            orientation="h",
            marker=dict(
                color=bar_colors,
                line=dict(color="#0f2942", width=1),
                opacity=0.88,
            ),
            text=[f"{p:.1f}%" for p in percentages],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Model Probability: %{x:.2f}%<extra></extra>",
        )
    )

    max_p = max(percentages) if percentages else 100
    fig.update_layout(
        title=dict(
            text="<b>Multiclass Diagnostic Probabilities (7 Categories)</b>",
            font=dict(size=15, color="#0f2942"),
            x=0.0,
        ),
        xaxis=dict(
            title="Model Softmax Probability (%)",
            range=[0, min(100, max(max_p * 1.25, 25))],
            showgrid=True,
            gridcolor="#e2e8f0",
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(size=11, color="#1e293b", family="sans-serif"),
        ),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=10, r=20, t=40, b=40),
        height=320,
    )

    st.plotly_chart(fig, use_container_width=True)


def render_referral_card(prediction_result: Dict[str, Any]):
    """
    Render prominent clinical referral card based on model prediction and confidence.
    """
    ref = prediction_result["referral"]
    code = prediction_result["predicted_code"].upper()
    name = prediction_result["predicted_name"]
    conf = prediction_result["confidence_percentage"]
    action = ref["action"]
    flag = ref["flag"]
    is_uncertain = prediction_result["is_uncertain"]
    is_high = prediction_result["is_high_priority"]

    if is_uncertain:
        card_class = "risk-card-uncertain"
        header_color = "#475569"
        badge_style = "background-color: #64748b; color: #ffffff;"
    elif is_high:
        card_class = "risk-card-high"
        header_color = "#b91c1c"
        badge_style = "background-color: #dc2626; color: #ffffff;"
    else:
        card_class = "risk-card-routine"
        header_color = "#047857"
        badge_style = "background-color: #0d9488; color: #ffffff;"

    st.markdown(
        f"""
        <div class="{card_class}">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                <span style="font-weight: 700; font-size: 1.1rem; color: {header_color};">{flag}</span>
                <span class="badge-tag" style="{badge_style}">{ref['tier']}</span>
            </div>
            <div style="font-size: 1.25rem; font-weight: 700; color: #0f2942; margin-bottom: 0.35rem;">
                Top Candidate: {name} ({code}) — {conf:.1f}% Confidence
            </div>
            <p style="font-size: 0.95rem; color: #334155; margin-bottom: 0.75rem; line-height: 1.5;">
                {action}
            </p>
            <div style="font-size: 0.85rem; color: #64748b; border-top: 1px solid rgba(0,0,0,0.08); padding-top: 0.5rem;">
                <strong>Next Step Directive:</strong> Schedule an in-person dermoscopic evaluation. 
                Do not attempt self-treatment or delay clinical review.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics_summary(metrics_dict: Dict[str, Any]):
    """Render 4-column metric grid for model evaluation summary."""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value">{metrics_dict.get('overall_accuracy', 0)*100:.2f}%</div>
                <div class="metric-label">Overall Accuracy</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value">{metrics_dict.get('balanced_accuracy', 0)*100:.2f}%</div>
                <div class="metric-label">Balanced Accuracy</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value">{metrics_dict.get('macro_f1', 0)*100:.2f}%</div>
                <div class="metric-label">Macro F1-Score</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value">{metrics_dict.get('macro_roc_auc', 0):.3f}</div>
                <div class="metric-label">Macro ROC-AUC</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_supported_categories_grid():
    """Render responsive catalog of all 7 supported skin lesion categories."""
    categories_info = [
        ("MEL", "Melanoma", "High Priority", "#dc2626", "#fef2f2", CLASS_DESCRIPTIONS["mel"]),
        ("BCC", "Basal Cell Carcinoma", "High Priority", "#dc2626", "#fef2f2", CLASS_DESCRIPTIONS["bcc"]),
        ("AKIEC", "Actinic Keratosis / Bowen's", "High Priority", "#d97706", "#fffbeb", CLASS_DESCRIPTIONS["akiec"]),
        ("NV", "Melanocytic Nevus (Mole)", "Routine Care", "#0d9488", "#f0fdfa", CLASS_DESCRIPTIONS["nv"]),
        ("BKL", "Benign Keratosis-like", "Routine Care", "#0d9488", "#f0fdfa", CLASS_DESCRIPTIONS["bkl"]),
        ("DF", "Dermatofibroma", "Routine Care", "#0d9488", "#f0fdfa", CLASS_DESCRIPTIONS["df"]),
        ("VASC", "Vascular Lesion", "Routine Care", "#0d9488", "#f0fdfa", CLASS_DESCRIPTIONS["vasc"]),
    ]

    cols = st.columns(2)
    for idx, (code, name, tier, border_color, bg_color, desc) in enumerate(categories_info):
        col = cols[idx % 2]
        with col:
            st.markdown(
                f"""
                <div class="category-mini-card" style="border-left: 4px solid {border_color}; background-color: {bg_color};">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.25rem;">
                        <strong>{name} (<code>{code}</code>)</strong>
                        <span class="badge-tag" style="background-color: {border_color}; color: #ffffff;">{tier}</span>
                    </div>
                    <div style="font-size: 0.85rem; color: #475569; line-height: 1.4;">
                        {desc}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
