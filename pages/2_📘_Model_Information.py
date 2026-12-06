"""
Model Architecture, Transfer Learning & Technical Methodology Documentation.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import sys
from pathlib import Path
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui_components import (
    load_custom_css,
    render_top_navbar,
    render_sidebar,
    render_header,
    render_section_heading,
    render_disclaimer,
    render_supported_categories_grid,
    render_footer,
)
from src.interactive_3d_models import (
    render_3d_dermoscope_cnn_model,
    render_3d_skin_layers_model,
)

st.set_page_config(
    page_title="Model Architecture | DermAssist AI",
    page_icon="📘",
    layout="wide",
)

load_custom_css()
render_sidebar()
render_top_navbar(active_page="info")

render_header(
    title="Model Architecture",
    subtitle="MobileNetV2 backbone specs, two-stage fine-tuning, and lesion-grouped HAM10000 preprocessing.",
    badge_text="MobileNetV2 · ImageNet1K_V2",
)
render_disclaimer()

# ------------------------------------------------------------------------------
# 1. BACKBONE SPECIFICATIONS & MECHANICS
# ------------------------------------------------------------------------------
render_section_heading("MobileNetV2 Backbone", "cpu")

b1, b2, b3, b4 = st.columns(4, gap="small")
backbone_tiles = [
    (b1, "2.55M", "Parameters", "1,280 → 256 → 7 custom head"),
    (b2, "9.98 MB", "Checkpoint", "Lightweight CPU deployment"),
    (b3, "224 × 224", "Input Tensor", "RGB float32 · ImageNet norm"),
    (b4, "~55 ms", "CPU Latency", "18.2 img/s single-image mean"),
]
for col, val, lbl, sub in backbone_tiles:
    with col:
        st.markdown(
            f'<div class="spec-tile">'
            f'<div class="spec-tile-val">{val}</div>'
            f'<div class="spec-tile-lbl">{lbl}</div>'
            f'<div class="spec-tile-sub">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

m1, m2, m3 = st.columns(3, gap="medium")
mechanics = [
    (m1, "01", "Inverted Residuals", "Skip connections link narrow bottlenecks to preserve memory and gradient flow."),
    (m2, "02", "Depthwise Separable Conv", "Splits 3×3 spatial filtering from 1×1 projection, cutting MACs by 8–9×."),
    (m3, "03", "Linear Bottlenecks", "Omits ReLU at low-dimensional projections to prevent feature collapse."),
]
for col, num, title, desc in mechanics:
    with col:
        st.markdown(
            f'<div class="step-card">'
            f'<div class="step-num">{num}</div>'
            f'<div class="step-card-title">{title}</div>'
            f'<p class="step-card-desc">{desc}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
render_3d_dermoscope_cnn_model(height=395)

st.markdown("---")

# ------------------------------------------------------------------------------
# 2. TWO-STAGE TRANSFER LEARNING PROTOCOL
# ------------------------------------------------------------------------------
render_section_heading("Two-Stage Transfer Learning", "layers")

col_s1, col_s2 = st.columns(2, gap="medium")

with col_s1:
    st.markdown(
        '<div class="clinical-card" style="border-left: 4px solid #0d9488;">'
        '<span class="step-pill">Epochs 1–5</span>'
        '<h4 style="margin: 0 0 0.25rem 0;">Stage 1: Head Warmup</h4>'
        '<p class="step-card-desc">Stabilizes the 256-unit classifier before unfreezing convolutional filters.</p>'
        '<div class="kv-grid">'
        '<div class="kv-item"><div class="kv-k">Backbone</div><div class="kv-v">100% Frozen</div></div>'
        '<div class="kv-item"><div class="kv-k">Trainable Params</div><div class="kv-v">330,247</div></div>'
        '<div class="kv-item"><div class="kv-k">Optimizer</div><div class="kv-v">AdamW · 3e-4</div></div>'
        '<div class="kv-item"><div class="kv-k">Scheduler</div><div class="kv-v">Cosine Annealing</div></div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

with col_s2:
    st.markdown(
        '<div class="clinical-card" style="border-left: 4px solid #0284c7;">'
        '<span class="step-pill">Epochs 6–25</span>'
        '<h4 style="margin: 0 0 0.25rem 0;">Stage 2: End-to-End Fine-Tuning</h4>'
        '<p class="step-card-desc">Adapts deep convolutional filters to pigment networks and vascular patterns.</p>'
        '<div class="kv-grid">'
        '<div class="kv-item"><div class="kv-k">Backbone</div><div class="kv-v">Unfrozen (Full)</div></div>'
        '<div class="kv-item"><div class="kv-k">Differential LRs</div><div class="kv-v">5e-5 / 2e-4</div></div>'
        '<div class="kv-item"><div class="kv-k">Class Weights</div><div class="kv-v">Smoothed Inv-Freq</div></div>'
        '<div class="kv-item"><div class="kv-k">Regularization</div><div class="kv-v">Label Smooth 0.05</div></div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# 3. DATASET & DETERMINISTIC PREPROCESSING
# ------------------------------------------------------------------------------
render_section_heading("HAM10000 Splits & Preprocessing", "aperture")

d1, d2, d3, d4 = st.columns(4, gap="small")
dataset_tiles = [
    (d1, "10,015", "Total Images", "Multi-source dermoscopy"),
    (d2, "7,470", "Unique Lesions", "Grouped by lesion_id"),
    (d3, "6.7k / 1.3k / 2.0k", "Train / Val / Test", "Grouped 5-fold split"),
    (d4, "0.0%", "Patient Leakage", "Zero cross-split overlap"),
]
for col, val, lbl, sub in dataset_tiles:
    with col:
        st.markdown(
            f'<div class="spec-tile">'
            f'<div class="spec-tile-val">{val}</div>'
            f'<div class="spec-tile-lbl">{lbl}</div>'
            f'<div class="spec-tile-sub">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

p1, p2, p3, p4 = st.columns(4, gap="small")
prep_steps = [
    (p1, "01", "Validate RGB", "Checks integrity, ≥64×64 px, and pixel variance."),
    (p2, "02", "Resize 224²", "Deterministic spatial scaling to 224 × 224."),
    (p3, "03", "Scale [0, 1]", "Converts uint8 pixel channels to float32."),
    (p4, "04", "ImageNet Norm", "μ=[0.485, 0.456, 0.406] · σ=[0.229, 0.224, 0.225]."),
]
for col, num, title, desc in prep_steps:
    with col:
        st.markdown(
            f'<div class="step-card">'
            f'<div class="step-num">{num}</div>'
            f'<div class="step-card-title">{title}</div>'
            f'<p class="step-card-desc">{desc}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("---")

# ------------------------------------------------------------------------------
# 4. 3D CUTANEOUS HISTOLOGY & SEVEN CATEGORIES
# ------------------------------------------------------------------------------
render_section_heading("3D Cutaneous Histology & Seven Categories", "grid")
render_3d_skin_layers_model(height=450)
st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
render_supported_categories_grid()

st.markdown("---")

# ------------------------------------------------------------------------------
# 5. KNOWN LIMITATIONS
# ------------------------------------------------------------------------------
render_section_heading("Known Limitations", "shield")

l1, l2, l3, l4 = st.columns(4, gap="small")
limits = [
    (l1, "67% vs 1.1%", "Class Imbalance", "NV dominates HAM10000; rare DF recall is 27.3% (0.942 AUC)."),
    (l2, "54.9% → 61.7%", "Melanoma Recall", "100 argmax FNs out of 222 MEL; alert gate at P(MEL)≥0.30."),
    (l3, "Unfiltered", "Dermoscopic Artifacts", "Hair, bubbles, rulers, and vignetting are not auto-removed."),
    (l4, "224 × 224", "Downsampling", "Compresses fine dots and streaks from 600×450 originals."),
]
for col, val, lbl, sub in limits:
    with col:
        st.markdown(
            f'<div class="spec-tile" style="border-top: 3px solid #d97706;">'
            f'<div class="spec-tile-val" style="font-size: 1.25rem;">{val}</div>'
            f'<div class="spec-tile-lbl">{lbl}</div>'
            f'<div class="spec-tile-sub">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

render_footer()
