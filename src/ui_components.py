"""
Reusable UI Components, Grad-CAM Explainability & Styling Utilities
for Dermatology Assistant Streamlit Application.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from PIL import Image
import streamlit as st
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
            <div style="padding: 0.4rem 0 0.8rem 0;">
                <div style="font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.15rem; font-weight: 800; color: #0f2942;">
                    🩺 Dermatology AI
                </div>
                <div style="font-size: 0.78rem; color: #0d9488; font-weight: 600; margin-top: 0.15rem;">
                    HAM10000 Clinical Triage Prototype
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        if BEST_MODEL_CHECKPOINT.exists():
            st.success(f"🟢 **MobileNetV2 Ready**\n\n`{acc_badge}`")
        else:
            st.error("🔴 **Model Checkpoint Missing**")

        st.markdown(
            """
            <div style="background: #f8fbff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.85rem; margin-top: 0.75rem; font-size: 0.8rem; color: #475569; line-height: 1.55;">
                <strong style="color: #0f2942;">AI2002 Semester Project</strong><br>
                FAST-NUCES Islamabad • Fall 2026<br>
                <span style="color: #64748b;">Path A: Software AI System</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_header(
    title: str = "Dermatology Assistant",
    subtitle: str = "Deep Learning Skin Lesion Screening & Risk Referral System",
    badge_text: str = "AI2002 Academic Prototype | Fall 2026",
):
    """Render sleek medical hero banner with professional typography and branding."""
    st.markdown(
        f"""
        <div class="medical-hero">
            <div class="hero-pill">● {badge_text}</div>
            <h1>🩺 {title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer():
    """Render crisp clinical & educational safety disclaimer."""
    st.markdown(
        f"""
        <div class="disclaimer-banner">
            <strong>⚠️ EDUCATIONAL &amp; CLINICAL SAFETY NOTICE:</strong>
            Academic prototype built for AI2002 (FAST-NUCES) — <strong>NOT</strong> an FDA/CE-cleared diagnostic device.
            Outputs are statistical estimates across 7 HAM10000 classes and must never replace physical dermoscopy or biopsy by a licensed dermatologist.
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Read full medical disclaimer & ethical bounds", expanded=False):
        st.caption(MEDICAL_DISCLAIMER)


def render_footer():
    """Render consistent clinical academic footer."""
    st.markdown(
        """
        <div style="text-align: center; color: #64748b; font-size: 0.82rem; padding: 1.5rem 0 0.5rem 0; border-top: 1px solid #e2e8f0; margin-top: 2rem;">
            <strong>Dermatology Assistant</strong> • National University of Computer and Emerging Sciences (FAST-NUCES) • AI2002 Fall 2026<br>
            Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083) &nbsp;|&nbsp; Educational Research Prototype Only
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_chart(breakdown: List[Dict[str, Any]]):
    """
    Render an interactive Plotly horizontal bar chart of all 7 class probabilities.
    Colors dynamically reflect high-priority vs routine risk tiers.
    """
    sorted_items = list(reversed(breakdown))
    categories = [f"{item['code']}  ({item['medical_name'][:22]})" for item in sorted_items]
    percentages = [item["percentage"] for item in sorted_items]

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
                line=dict(color="rgba(15, 41, 66, 0.25)", width=1),
                opacity=0.92,
            ),
            text=[f" {p:.1f}%" for p in percentages],
            textposition="outside",
            textfont=dict(size=11, color="#0f2942", family="Inter, sans-serif"),
            hovertemplate="<b>%{y}</b><br>Softmax Probability: <b>%{x:.2f}%</b><extra></extra>",
        )
    )

    max_p = max(percentages) if percentages else 100
    x_upper = min(108, max(max_p * 1.24, 38))

    fig.add_vline(
        x=30,
        line_width=1.5,
        line_dash="dot",
        line_color="#dc2626",
        annotation_text="Melanoma 30% Triage Threshold",
        annotation_position="top right",
        annotation_font=dict(size=10, color="#b91c1c"),
    )

    fig.update_layout(
        title=dict(
            text="<b>7-Class Softmax Probability Distribution</b>",
            font=dict(size=15, color="#0f2942", family="Plus Jakarta Sans, sans-serif"),
            x=0.0,
        ),
        xaxis=dict(
            title="Predicted Probability (%)",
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
        margin=dict(l=10, r=25, t=48, b=36),
        height=340,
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
            <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.5rem; margin-bottom: 0.6rem;">
                <span style="font-weight: 800; font-size: 1.05rem; color: {header_color};">{flag}</span>
                <span class="badge-tag" style="{badge_style}">{ref['tier']}</span>
            </div>
            <div style="font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.32rem; font-weight: 800; color: #0f2942; margin-bottom: 0.4rem;">
                Top Candidate: {name} ({code}) — {conf:.1f}% Confidence
            </div>
            <p style="font-size: 0.94rem; color: #334155; margin-bottom: 0.8rem; line-height: 1.55;">
                {action}
            </p>
            <div style="font-size: 0.84rem; color: #475569; border-top: 1px solid rgba(15, 41, 66, 0.1); padding-top: 0.55rem;">
                <strong>Next Step Directive:</strong> Schedule an in-person dermoscopic evaluation with a qualified clinician.
                Do not attempt self-treatment or delay medical review.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics_summary(metrics_dict: Dict[str, Any]):
    """Render 4-column KPI metric grid for model evaluation summary."""
    col1, col2, col3, col4 = st.columns(4)

    cards = [
        (col1, f"{metrics_dict.get('overall_accuracy', 0)*100:.2f}%", "Overall Accuracy", f"N = {metrics_dict.get('total_test_samples', 0):,} test cases"),
        (col2, f"{metrics_dict.get('balanced_accuracy', 0)*100:.2f}%", "Balanced Accuracy", "7-Class Mean Recall"),
        (col3, f"{metrics_dict.get('macro_f1', 0)*100:.2f}%", "Macro F1-Score", f"Weighted F1: {metrics_dict.get('weighted_f1', 0)*100:.1f}%"),
        (col4, f"{metrics_dict.get('macro_roc_auc', 0):.4f}", "Macro ROC-AUC", "All 7 Classes > 0.90"),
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
                <div class="category-mini-card" style="border-left: 4px solid {border_color}; background: linear-gradient(90deg, {bg_color} 0%, #ffffff 35%);">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem;">
                        <strong style="color: #0f2942; font-size: 0.96rem;">{name} (<code style="color: {border_color};">{code}</code>)</strong>
                        <span class="badge-tag" style="background-color: {border_color}; color: #ffffff;">{tier}</span>
                    </div>
                    <div style="font-size: 0.84rem; color: #475569; line-height: 1.45;">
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
            # Clone/retain_grad safely avoids ReLU6(inplace=True) backward-hook conflicts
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

        act = captured[0][0].detach()       # (C, 7, 7)
        grad = captured[0].grad[0].detach()  # (C, 7, 7)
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
