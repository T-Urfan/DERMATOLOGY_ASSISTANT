"""
Reusable UI Components, 3D Hero Visualization, Grad-CAM Explainability & Design System Helpers
for Dermatology Assistant Streamlit Application.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BEST_MODEL_CHECKPOINT,
    CLASS_MAP,
    CLASS_NAMES,
    CLASS_DESCRIPTIONS,
    MEDICAL_DISCLAIMER,
)


def load_custom_css():
    """Inject custom CSS styling from assets/style.css."""
    css_path = PROJECT_ROOT / "assets" / "style.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def render_top_navbar(active_page: str = "home"):
    """Render sleek translucent top SaaS navigation bar using native st.page_link routing."""
    with st.container():
        st.markdown('<div class="top-nav-marker" style="display:none;"></div>', unsafe_allow_html=True)
        nav_cols = st.columns([2.1, 1.0, 1.15, 1.15, 1.15, 0.95], gap="small")
        with nav_cols[0]:
            st.markdown(
                """
                <div style="display:flex; align-items:center; gap:0.55rem; padding:0.28rem 0.25rem;">
                    <span style="display:inline-flex; align-items:center; justify-content:center; width:28px; height:28px; border-radius:8px; background:linear-gradient(135deg,#0f2942,#0d9488); color:#fff; font-size:0.9rem; font-weight:800;">+</span>
                    <span style="font-family:'Plus Jakarta Sans',sans-serif; font-weight:800; font-size:0.98rem; color:#0f2942;">DermAssist <span style="color:#0d9488;">AI</span></span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        links = [
            ("home", "app.py", "Overview", "🏠"),
            ("analysis", "pages/1_🔬_Lesion_Analysis.py", "Skin Analysis", "🔬"),
            ("info", "pages/2_📘_Model_Information.py", "Architecture", "📘"),
            ("perf", "pages/3_📊_Model_Performance.py", "Performance", "📊"),
            ("about", "pages/4_ℹ️_About_Project.py", "About", "ℹ️"),
        ]
        for idx, (key, page_path, label, icon) in enumerate(links, start=1):
            with nav_cols[idx]:
                st.page_link(page_path, label=label, icon=icon, use_container_width=True)


def render_sidebar():
    """Render unified clinical navigation & engine telemetry sidebar across all pages."""
    metrics_path = PROJECT_ROOT / "reports" / "test_metrics.json"
    acc_badge = "Verified Benchmark"
    if metrics_path.exists():
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                m = json.load(f)
            acc_badge = f"{m.get('overall_accuracy', 0)*100:.2f}% Test Acc • {m.get('macro_roc_auc', 0):.3f} AUC"
        except Exception:
            pass

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0 0.7rem 0;">
                <div style="font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.15rem; font-weight: 800; color: #0f2942;">
                    🩺 DermAssist AI
                </div>
                <div style="font-size: 0.77rem; color: #0d9488; font-weight: 600; margin-top: 0.15rem;">
                    HAM10000 Decision-Support System
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        if BEST_MODEL_CHECKPOINT.exists():
            st.success(f"🟢 **MobileNetV2 Active**\n\n`{acc_badge}`")
        else:
            st.error("🔴 **Model Checkpoint Missing**")

        st.markdown(
            """
            <div style="background: #f8fbff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 0.9rem; margin-top: 0.75rem; font-size: 0.8rem; color: #475569; line-height: 1.55;">
                <strong style="color: #0f2942;">AI2002 Semester Project</strong><br>
                FAST-NUCES Islamabad • Fall 2026<br>
                <span style="color: #64748b;">Path A: Software AI System</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_hero_3d_widget(acc_str: str = "81.88%", auc_str: str = "0.9469"):
    """
    Render a smooth 60fps interactive 3D-inspired volumetric neural dermoscopy sphere
    using zero-dependency HTML5 Canvas + mouse-reactive CSS 3D parallax rings.
    Respects prefers-reduced-motion accessibility settings.
    """
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        html, body {{
            width: 100%;
            height: 100%;
            background: transparent;
            overflow: hidden;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .stage {{
            position: relative;
            width: 100%;
            height: 330px;
            display: flex;
            align-items: center;
            justify-content: center;
            perspective: 950px;
        }}
        .tilt-shell {{
            position: relative;
            width: 310px;
            height: 310px;
            transform-style: preserve-3d;
            transition: transform 0.18s ease-out;
        }}
        .halo {{
            position: absolute;
            inset: 22px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(20, 184, 166, 0.25) 0%, rgba(6, 182, 212, 0.08) 52%, transparent 72%);
            filter: blur(8px);
            transform: translateZ(-20px);
        }}
        .orbit-ring {{
            position: absolute;
            inset: 14px;
            border-radius: 50%;
            border: 1px solid rgba(94, 234, 212, 0.22);
            transform: rotateX(68deg) rotateY(16deg);
            pointer-events: none;
        }}
        .orbit-ring-2 {{
            position: absolute;
            inset: 34px;
            border-radius: 50%;
            border: 1px dashed rgba(56, 189, 248, 0.28);
            transform: rotateX(-55deg) rotateY(-24deg);
            pointer-events: none;
        }}
        canvas#neuralSphere {{
            position: relative;
            width: 310px;
            height: 310px;
            display: block;
            z-index: 2;
        }}
        .glass-hud {{
            position: absolute;
            background: rgba(9, 26, 44, 0.72);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(94, 234, 212, 0.30);
            border-radius: 12px;
            padding: 8px 12px;
            color: #f8fafc;
            box-shadow: 0 12px 24px rgba(0, 0, 0, 0.28);
            z-index: 4;
            pointer-events: none;
        }}
        .hud-top {{
            top: 18px;
            right: -6px;
            transform: translateZ(36px);
        }}
        .hud-bottom {{
            bottom: 22px;
            left: -8px;
            transform: translateZ(42px);
        }}
        .hud-label {{
            font-size: 9px;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #99f6e4;
            font-weight: 700;
        }}
        .hud-value {{
            font-size: 13px;
            font-weight: 700;
            color: #ffffff;
            margin-top: 2px;
        }}
    </style>
    </head>
    <body>
    <div class="stage" id="stage">
        <div class="tilt-shell" id="tiltShell">
            <div class="halo"></div>
            <div class="orbit-ring"></div>
            <div class="orbit-ring-2"></div>
            <canvas id="neuralSphere" width="620" height="620"></canvas>
            <div class="glass-hud hud-top">
                <div class="hud-label">Sealed Test AUC</div>
                <div class="hud-value">{auc_str} OvR • {acc_str} Acc</div>
            </div>
            <div class="glass-hud hud-bottom">
                <div class="hud-label">Vision Backbone</div>
                <div class="hud-value">MobileNetV2 • 7 Classes</div>
            </div>
        </div>
    </div>
    <script>
    (function() {{
        const canvas = document.getElementById('neuralSphere');
        const ctx = canvas.getContext('2d');
        const shell = document.getElementById('tiltShell');
        const stage = document.getElementById('stage');
        const prefersReduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

        const W = canvas.width, H = canvas.height;
        const CX = W / 2, CY = H / 2, R = 188;

        // Fibonacci lattice points for uniform 3D dermoscopic neural sphere
        const N = 78;
        const pts = [];
        const golden = Math.PI * (3 - Math.sqrt(5));
        for (let i = 0; i < N; i++) {{
            const y = 1 - (i / (N - 1)) * 2;
            const r = Math.sqrt(1 - y * y);
            const theta = golden * i;
            pts.push({{
                x: Math.cos(theta) * r,
                y: y,
                z: Math.sin(theta) * r,
                highlight: (i % 7 === 0)
            }});
        }}

        let angleY = 0.4, angleX = 0.25;
        let mouseX = 0, mouseY = 0;

        if (!prefersReduced) {{
            stage.addEventListener('mousemove', (e) => {{
                const rect = stage.getBoundingClientRect();
                const nx = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
                const ny = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
                mouseX = nx;
                mouseY = ny;
                shell.style.transform = `rotateY(${{nx * 9}}deg) rotateX(${{-ny * 9}}deg)`;
            }});
            stage.addEventListener('mouseleave', () => {{
                mouseX = 0;
                mouseY = 0;
                shell.style.transform = 'rotateY(0deg) rotateX(0deg)';
            }});
        }}

        function drawFrame() {{
            ctx.clearRect(0, 0, W, H);

            // Subtle dermoscopic focal crosshairs
            ctx.save();
            ctx.strokeStyle = 'rgba(56, 189, 248, 0.14)';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(CX, CY, R * 0.72, 0, Math.PI * 2);
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(CX, CY, R * 1.12, 0, Math.PI * 2);
            ctx.stroke();
            ctx.restore();

            const cosY = Math.cos(angleY), sinY = Math.sin(angleY);
            const cosX = Math.cos(angleX + mouseY * 0.25), sinX = Math.sin(angleX + mouseY * 0.25);

            const proj = pts.map(p => {{
                const x1 = p.x * cosY - p.z * sinY;
                const z1 = p.z * cosY + p.x * sinY;
                const y2 = p.y * cosX - z1 * sinX;
                const z2 = z1 * cosX + p.y * sinX;
                const scale = 2.6 / (2.6 - z2 * 0.7);
                return {{
                    sx: CX + x1 * R * scale * 0.78,
                    sy: CY + y2 * R * scale * 0.78,
                    z: z2,
                    scale: scale,
                    highlight: p.highlight
                }};
            }});

            // Draw synaptic connections between neighboring nodes
            for (let i = 0; i < proj.length; i++) {{
                for (let j = i + 1; j < proj.length; j++) {{
                    const dx = proj[i].sx - proj[j].sx;
                    const dy = proj[i].sy - proj[j].sy;
                    const dist = Math.hypot(dx, dy);
                    if (dist < 105) {{
                        const depthAlpha = ((proj[i].z + proj[j].z) * 0.25 + 0.5);
                        const alpha = Math.max(0.03, Math.min(0.42, (1 - dist / 105) * 0.55 * depthAlpha));
                        ctx.strokeStyle = `rgba(45, 212, 191, ${{alpha.toFixed(3)}})`;
                        ctx.lineWidth = 1.3;
                        ctx.beginPath();
                        ctx.moveTo(proj[i].sx, proj[i].sy);
                        ctx.lineTo(proj[j].sx, proj[j].sy);
                        ctx.stroke();
                    }}
                }}
            }}

            // Depth sort nodes back-to-front
            proj.sort((a, b) => a.z - b.z);
            for (const p of proj) {{
                const alpha = Math.max(0.18, Math.min(1.0, (p.z + 1.25) * 0.45));
                const radius = (p.highlight ? 5.8 : 3.4) * p.scale * 0.75;
                ctx.beginPath();
                ctx.arc(p.sx, p.sy, radius, 0, Math.PI * 2);
                ctx.fillStyle = p.highlight
                    ? `rgba(56, 189, 248, ${{alpha.toFixed(3)}})`
                    : `rgba(94, 234, 212, ${{alpha.toFixed(3)}})`;
                ctx.fill();
            }}

            if (!prefersReduced) {{
                angleY += 0.0045 + mouseX * 0.004;
                requestAnimationFrame(drawFrame);
            }}
        }}

        drawFrame();
    }})();
    </script>
    </body>
    </html>
    """
    components.html(html_code, height=340, scrolling=False)


def render_header(
    title: str = "Dermatology Assistant",
    subtitle: str = "Deep Learning Skin Lesion Screening & Risk Referral System",
    badge_text: str = "AI2002 Academic Prototype | Fall 2026",
):
    """Render sleek midnight-navy compact page header transitioning into light clinical pages."""
    st.markdown(
        f"""
        <div class="medical-hero">
            <div class="hero-pill"><span class="hero-dot"></span> {badge_text}</div>
            <h1>🩺 {title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer():
    """Render crisp clinical & educational safety notice."""
    st.markdown(
        """
        <div class="disclaimer-banner">
            <strong>⚠️ EDUCATIONAL &amp; CLINICAL RESPONSIBILITY NOTICE:</strong>
            Academic decision-support prototype developed under AI2002 (FAST-NUCES) — <strong>NOT</strong> an FDA/CE-cleared medical device.
            Outputs represent statistical model confidence across 7 HAM10000 categories and must <strong>never</strong> replace physical examination or biopsy by a qualified dermatologist.
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Read full medical disclaimer & ethical boundaries", expanded=False):
        st.caption(MEDICAL_DISCLAIMER)


def render_footer():
    """Render consistent clinical academic footer."""
    st.markdown(
        """
        <div style="text-align: center; color: #64748b; font-size: 0.82rem; padding: 1.6rem 0 0.5rem 0; border-top: 1px solid rgba(15, 41, 66, 0.08); margin-top: 2.25rem;">
            <strong style="color: #0f2942;">DermAssist AI — Dermatology Assistant</strong> &nbsp;•&nbsp;
            FAST-NUCES Islamabad &nbsp;•&nbsp; AI2002 Fall 2026<br>
            Abdullah Mohzar (24i3124) &nbsp;•&nbsp; Sarim Saeed (24i3069) &nbsp;•&nbsp; Taaha Urfan (24i3083) &nbsp;|&nbsp; Academic Research Prototype Only
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_animated_score_bars(breakdown: List[Dict[str, Any]]):
    """
    Render smooth horizontal animated score bars for all 7 diagnostic classes,
    clearly communicating model confidence without diagnostic confirmation claims.
    """
    rows_html = []
    for idx, item in enumerate(breakdown):
        pct = max(0.0, min(100.0, float(item["percentage"])))
        bar_grad = (
            "linear-gradient(90deg, #dc2626 0%, #f59e0b 100%)"
            if item["is_high_priority"]
            else "linear-gradient(90deg, #0d9488 0%, #0284c7 100%)"
        )
        tier_tag = "Specialist Review Tier" if item["is_high_priority"] else "Standard Follow-Up Tier"
        delay = f"{idx * 0.06:.2f}s"
        # Zero leading indentation so CommonMark never parses nested lines as code blocks
        row = (
            f'<div class="score-row">'
            f'<div class="score-row-header">'
            f'<span class="score-row-name"><code>{item["code"]}</code> &nbsp;{item["medical_name"]} '
            f'<span style="color:#64748b; font-size:0.74rem; font-weight:500;">({tier_tag})</span></span>'
            f'<span class="score-row-pct">{pct:.2f}%</span>'
            f'</div>'
            f'<div class="score-track">'
            f'<div class="score-fill" style="width: {max(pct, 0.8):.2f}%; background: {bar_grad}; animation-delay: {delay};"></div>'
            f'</div>'
            f'</div>'
        )
        rows_html.append(row)

    container_html = (
        '<div class="score-bar-container">'
        '<div style="font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #64748b; margin-bottom: 0.85rem;">'
        'Animated 7-Class Model Confidence Distribution'
        '</div>'
        + "".join(rows_html)
        + '</div>'
    )
    st.markdown(container_html, unsafe_allow_html=True)


def render_probability_chart(breakdown: List[Dict[str, Any]]):
    """
    Render an interactive Plotly horizontal bar chart of all 7 model confidence scores.
    """
    sorted_items = list(reversed(breakdown))
    categories = [f"{item['code']}  ({item['medical_name'][:22]})" for item in sorted_items]
    percentages = [item["percentage"] for item in sorted_items]

    bar_colors = [
        "#ef4444" if item["is_high_priority"] else "#0284c7"
        for item in sorted_items
    ]

    fig = go.Figure(
        go.Bar(
            x=percentages,
            y=categories,
            orientation="h",
            marker=dict(
                color=bar_colors,
                line=dict(color="rgba(15, 41, 66, 0.2)", width=1),
                opacity=0.9,
            ),
            text=[f" {p:.1f}%" for p in percentages],
            textposition="outside",
            textfont=dict(size=11, color="#0f2942", family="JetBrains Mono, monospace"),
            hovertemplate="<b>%{y}</b><br>Model Confidence: <b>%{x:.2f}%</b><extra></extra>",
        )
    )

    max_p = max(percentages) if percentages else 100
    x_upper = min(108, max(max_p * 1.24, 38))

    fig.add_vline(
        x=30,
        line_width=1.5,
        line_dash="dot",
        line_color="#dc2626",
        annotation_text="30% MEL Triage Cue",
        annotation_position="top right",
        annotation_font=dict(size=10, color="#b91c1c"),
    )

    fig.update_layout(
        title=dict(
            text="<b>Interactive Model Confidence Breakdown</b>",
            font=dict(size=14, color="#0f2942", family="Plus Jakarta Sans, sans-serif"),
            x=0.0,
        ),
        xaxis=dict(
            title="Model Softmax Confidence (%)",
            range=[0, x_upper],
            showgrid=True,
            gridcolor="#eef2f7",
            zeroline=False,
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(size=11, color="#1e293b", family="Inter, sans-serif"),
        ),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=10, r=25, t=46, b=36),
        height=340,
    )

    st.plotly_chart(fig, use_container_width=True)


def render_referral_card(prediction_result: Dict[str, Any]):
    """
    Render medically responsible assessment card strictly separating model confidence from diagnosis.
    Never creates false reassurance or implies confirmed diagnostic certainty.
    """
    ref = prediction_result["referral"]
    code = prediction_result["predicted_code"].upper()
    name = prediction_result["predicted_name"]
    conf = prediction_result["confidence_percentage"]
    action = ref["action"]
    is_uncertain = prediction_result["is_uncertain"]
    is_high = prediction_result["is_high_priority"]

    if is_uncertain:
        card_class = "risk-card-uncertain"
        header_color = "#475569"
        badge_style = "background-color: #64748b; color: #ffffff;"
        headline_flag = "⚠️ INCONCLUSIVE OUTPUT — LOW MODEL CONFIDENCE"
        tier_label = "Uncertain / Clinical Review Advised"
    elif is_high:
        card_class = "risk-card-high"
        header_color = "#b91c1c"
        badge_style = "background-color: #dc2626; color: #ffffff;"
        headline_flag = "🔶 HIGH-PRIORITY ASSESSMENT CATEGORY PREDICTED"
        tier_label = "Specialist Assessment Recommended"
    else:
        card_class = "risk-card-routine"
        header_color = "#0369a1"
        badge_style = "background-color: #0284c7; color: #ffffff;"
        headline_flag = "📋 NON-PRIORITY PATTERN PREDICTED (REQUIRES CLINICAL VERIFICATION)"
        tier_label = "Clinical Correlation Recommended"

    st.markdown(
        f"""
        <div class="{card_class}">
            <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.5rem; margin-bottom: 0.65rem;">
                <span style="font-weight: 800; font-size: 0.98rem; color: {header_color};">{headline_flag}</span>
                <span class="badge-tag" style="{badge_style}">{tier_label}</span>
            </div>
            <div style="font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.32rem; font-weight: 800; color: #0f2942; margin-bottom: 0.35rem;">
                Top Predicted Category: {name} (<code>{code}</code>)
            </div>
            <div style="font-size: 0.88rem; font-weight: 600; color: #334155; margin-bottom: 0.65rem;">
                Model Softmax Confidence: <span class="mono-metric" style="color: #0f2942;">{conf:.2f}%</span>
                <span style="color: #64748b; font-weight: 500;">(Statistical network output — not a clinical probability or confirmed diagnosis)</span>
            </div>
            <p style="font-size: 0.94rem; color: #334155; margin-bottom: 0.8rem; line-height: 1.55;">
                {action}
            </p>
            <div style="font-size: 0.84rem; color: #475569; border-top: 1px solid rgba(15, 41, 66, 0.1); padding-top: 0.55rem;">
                <strong>Medical Responsibility Guidance:</strong> Even when the model predicts a non-malignant pattern, automated predictions have false negatives and cannot rule out skin cancer. Always seek assessment from a qualified healthcare professional.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics_summary(metrics_dict: Dict[str, Any]):
    """Render 4-column KPI metric grid for verified evaluation metrics."""
    col1, col2, col3, col4 = st.columns(4)

    cards = [
        (col1, f"{metrics_dict.get('overall_accuracy', 0)*100:.2f}%", "Test Accuracy", f"N = {metrics_dict.get('total_test_samples', 0):,} sealed images"),
        (col2, f"{metrics_dict.get('balanced_accuracy', 0)*100:.2f}%", "Balanced Recall", "Unweighted 7-Class Mean"),
        (col3, f"{metrics_dict.get('macro_f1', 0)*100:.2f}%", "Macro F1-Score", f"Weighted F1: {metrics_dict.get('weighted_f1', 0)*100:.2f}%"),
        (col4, f"{metrics_dict.get('macro_roc_auc', 0):.4f}", "Macro ROC-AUC", "One-vs-Rest Multiclass"),
    ]

    for col, val, label, sub in cards:
        with col:
            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="metric-value">{val}</div>
                    <div class="metric-label">{label}</div>
                    <div class="metric-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_supported_categories_grid():
    """Render responsive catalog of all 7 supported skin lesion categories."""
    categories_info = [
        ("MEL", "Melanoma", "High-Priority Review", "#dc2626", "#fef2f2", CLASS_DESCRIPTIONS["mel"]),
        ("BCC", "Basal Cell Carcinoma", "High-Priority Review", "#dc2626", "#fef2f2", CLASS_DESCRIPTIONS["bcc"]),
        ("AKIEC", "Actinic Keratosis / Bowen's", "High-Priority Review", "#d97706", "#fffbeb", CLASS_DESCRIPTIONS["akiec"]),
        ("NV", "Melanocytic Nevus (Mole)", "Standard Follow-Up", "#0284c7", "#f0f9ff", CLASS_DESCRIPTIONS["nv"]),
        ("BKL", "Benign Keratosis-like", "Standard Follow-Up", "#0284c7", "#f0f9ff", CLASS_DESCRIPTIONS["bkl"]),
        ("DF", "Dermatofibroma", "Standard Follow-Up", "#0284c7", "#f0f9ff", CLASS_DESCRIPTIONS["df"]),
        ("VASC", "Vascular Lesion", "Standard Follow-Up", "#0284c7", "#f0f9ff", CLASS_DESCRIPTIONS["vasc"]),
    ]

    cols = st.columns(2)
    for idx, (code, name, tier, border_color, bg_color, desc) in enumerate(categories_info):
        col = cols[idx % 2]
        with col:
            st.markdown(
                f"""
                <div class="category-mini-card" style="border-left: 4px solid {border_color}; background: linear-gradient(90deg, {bg_color} 0%, #ffffff 32%);">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem;">
                        <strong style="color: #0f2942; font-size: 0.96rem;">{name} (<code style="color: {border_color};">{code}</code>)</strong>
                        <span class="badge-tag" style="background-color: {border_color}; color: #ffffff;">{tier}</span>
                    </div>
                    <div style="font-size: 0.84rem; color: #475569; line-height: 1.48;">
                        {desc}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def generate_gradcam_overlay(
    image: Image.Image,
    target_class_code: str,
    alpha: float = 0.42,
) -> Optional[Image.Image]:
    """
    Generate a genuine Grad-CAM visual attention heatmap overlay on the input image
    using the cached MobileNetV2 model's final convolutional block (backbone.features[-1]).
    """
    try:
        import torch
        import matplotlib
        from src.prediction_service import load_cached_model
        from src.preprocessing import preprocess_numpy

        model, device = load_cached_model()
        target_idx = CLASS_MAP.get(target_class_code.lower())
        if target_idx is None:
            return None

        rgb_img = image.convert("RGB")
        chw = preprocess_numpy(rgb_img)
        input_tensor = torch.from_numpy(chw).unsqueeze(0).to(device)
        input_tensor.requires_grad_(True)

        captured = []
        target_layer = model.backbone.features[-1]

        def fwd_hook(_module, _inp, out):
            out.retain_grad()
            captured.append(out)

        handle = target_layer.register_forward_hook(fwd_hook)

        try:
            model.eval()
            model.zero_grad(set_to_none=True)
            logits = model(input_tensor)
            score = logits[0, target_idx]
            score.backward()
        finally:
            handle.remove()

        if not captured or captured[0].grad is None:
            return None

        act = captured[0][0].detach()
        grad = captured[0].grad[0].detach()
        model.zero_grad(set_to_none=True)

        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        orig_w, orig_h = rgb_img.size
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((orig_w, orig_h), Image.Resampling.BILINEAR)
        cam_norm = np.array(cam_img, dtype=np.float32) / 255.0

        cmap = matplotlib.colormaps["jet"] if hasattr(matplotlib, "colormaps") else matplotlib.cm.get_cmap("jet")
        heatmap_rgba = cmap(cam_norm)
        heatmap_rgb = (heatmap_rgba[:, :, :3] * 255).astype(np.uint8)
        base_np = np.array(rgb_img, dtype=np.float32)
        blended = np.clip((1.0 - alpha) * base_np + alpha * heatmap_rgb.astype(np.float32), 0, 255).astype(np.uint8)
        return Image.fromarray(blended)
    except Exception:
        return None
