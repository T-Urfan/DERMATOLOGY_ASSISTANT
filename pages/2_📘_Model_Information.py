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
    title="Model Architecture & Methodology",
    subtitle="Technical Specifications of MobileNetV2, Two-Stage Transfer Learning & HAM10000 Preprocessing",
    badge_text="AI2002 Deep Learning Architecture",
)
render_disclaimer()

# ------------------------------------------------------------------------------
# 1. ARCHITECTURE OVERVIEW
# ------------------------------------------------------------------------------
render_section_heading("1. Neural Network Architecture: MobileNetV2", "cpu")

col_arch1, col_arch2 = st.columns([1.2, 0.8], gap="large")

with col_arch1:
    st.markdown(
        """
        **DermAssist AI** employs **MobileNetV2** (Sandler et al., 2018), a lightweight convolutional neural network
        engineered for high representational efficiency and low-latency CPU deployment.

        ### Key Architectural Mechanisms
        1. **Inverted Residual Blocks:** Connect compact bottleneck representations using residual skip connections to minimize memory footprint.
        2. **Depthwise Separable Convolutions:** Factorize standard $3 \\times 3$ convolutions into channel-wise depthwise filtering followed by $1 \\times 1$ pointwise projection, cutting multiply-accumulate cost by ~$8\\times$–$9\\times$.
        3. **Linear Bottlenecks:** Omit non-linear activations at narrow bottleneck projections to preserve manifold expressiveness.
        """
    )

with col_arch2:
    st.markdown(
        '<div class="clinical-card" style="border-top: 3px solid #0d9488;">'
        '<h4 style="margin: 0 0 0.75rem 0;">Architecture Specifications</h4>'
        '<ul style="font-size: 0.9rem; color: #475569; line-height: 1.65; padding-left: 1.2rem; margin: 0;">'
        '<li><strong>Base Backbone:</strong> MobileNetV2 (ImageNet1K_V2 Pretrained)</li>'
        '<li><strong>Input Tensor:</strong> <code>3 × 224 × 224</code> RGB</li>'
        '<li><strong>Feature Bottleneck:</strong> 1,280-dim Pooled Vector</li>'
        '<li><strong>Custom Head:</strong> Dropout(0.3) → Linear(1280, 256) → BatchNorm1d → ReLU → Dropout(0.21) → Linear(256, 7)</li>'
        '<li><strong>Parameter Count:</strong> 2,554,119 Total Parameters</li>'
        '<li><strong>Target Classes:</strong> 7 HAM10000 Categories</li>'
        '</ul>'
        '</div>',
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
render_3d_dermoscope_cnn_model(height=395)

st.markdown("---")

# ------------------------------------------------------------------------------
# 2. TWO-STAGE TRANSFER LEARNING PROTOCOL
# ------------------------------------------------------------------------------
render_section_heading("2. Two-Stage Transfer Learning Protocol", "layers")

st.markdown(
    "To specialize general ImageNet edge/texture detectors to dermoscopic pigment networks without destabilizing pretrained weights, "
    "training executed across two progressive stages:"
)

col_s1, col_s2 = st.columns(2, gap="medium")

with col_s1:
    st.markdown(
        '<div class="clinical-card" style="border-left: 4px solid #0d9488;">'
        '<span class="step-pill">Epochs 1–5</span>'
        '<h4 style="margin: 0 0 0.5rem 0;">Stage 1: Classifier Head Warmup</h4>'
        '<p style="font-size: 0.9rem; color: #475569; line-height: 1.58; margin: 0;">'
        '<strong>Backbone Status:</strong> 100% Frozen (gradient updates disabled).<br>'
        '<strong>Trainable Scope:</strong> 256-unit classification head only (330,247 params).<br>'
        '<strong>Optimizer &amp; LR:</strong> AdamW (<code>lr=3e-4</code>, Cosine Annealing).<br>'
        '<strong>Purpose:</strong> Stabilizes head weights prior to unfreezing convolutional filters.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

with col_s2:
    st.markdown(
        '<div class="clinical-card" style="border-left: 4px solid #0f2942;">'
        '<span class="step-pill">Epochs 6–25</span>'
        '<h4 style="margin: 0 0 0.5rem 0;">Stage 2: End-to-End Fine-Tuning</h4>'
        '<p style="font-size: 0.9rem; color: #475569; line-height: 1.58; margin: 0;">'
        '<strong>Backbone Status:</strong> Entire backbone unfrozen end-to-end.<br>'
        '<strong>Differential LRs:</strong> Features <code>5e-5</code> • Classifier Head <code>2e-4</code>.<br>'
        '<strong>Loss Function:</strong> Smoothed inverse-frequency weights + Label Smoothing (0.05).<br>'
        '<strong>Purpose:</strong> Adapts higher-order filters to pigment &amp; vascular structures.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# 3. DATASET & PREPROCESSING PIPELINE
# ------------------------------------------------------------------------------
render_section_heading("3. Dataset & Preprocessing Pipeline", "aperture")

col_data, col_prep = st.columns(2, gap="large")

with col_data:
    st.markdown("### **The HAM10000 Benchmark Dataset**")
    st.markdown(
        """
        Compiled by the Medical University of Vienna and University of Queensland:
        - **Total Images:** 10,015 dermoscopic photographs.
        - **Unique Lesions:** 7,470 distinct lesions (`lesion_id`).
        - **Ground Truth Confirmation:** Histopathology (53.3%), follow-up dermoscopy (37.0%), expert consensus (9.0%).
        - **Data Partitioning:** Train ($N=6{,}678$), Validation ($N=1{,}323$), Test ($N=2{,}014$) via `StratifiedGroupKFold` grouped strictly by `lesion_id` to guarantee **zero data leakage**.
        """
    )

with col_prep:
    st.markdown("### **Deterministic Image Standardization**")
    st.markdown(
        """
        Every uploaded image undergoes identical preprocessing to evaluation:
        1. **Format & Integrity Check:** Verifies valid RGB decoding, dimensions ($\\ge 64\\times 64$ px), and pixel variance.
        2. **Spatial Rescaling:** Resized cleanly to $224 \\times 224$ pixels.
        3. **Tensor Scaling:** Cast from $[0, 255]$ uint8 to $[0.0, 1.0]$ float32.
        4. **ImageNet Normalization:**
           $$\\mu = [0.485, 0.456, 0.406], \\quad \\sigma = [0.229, 0.224, 0.225]$$
        """
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# 4. SUPPORTED CATEGORIES
# ------------------------------------------------------------------------------
render_section_heading("4. Interactive 3D Cutaneous Histology & Seven Categories", "grid")
render_3d_skin_layers_model(height=450)
st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
render_supported_categories_grid()

st.markdown("---")

# ------------------------------------------------------------------------------
# 5. LIMITATIONS & ERROR SOURCES
# ------------------------------------------------------------------------------
render_section_heading("5. Technical Limitations & Sources of Error", "shield")

st.markdown(
    """
    In compliance with ethical AI standards, key model limitations are disclosed transparently:

    1. **Class Imbalance Impact:**  
       Benign Melanocytic Nevi comprise ~67% of HAM10000 while Dermatofibroma represents ~1.1%, lowering rare-class recall (`DF`: 27.27% despite 0.9422 AUC).
    2. **Melanoma False Negatives:**  
       Under standard argmax, Melanoma recall is 54.95% (`122 TP / 100 FN`), increasing to 61.71% under the `P(MEL) >= 0.30` alert threshold. Automated predictions must never replace clinical dermoscopy.
    3. **Dermoscopic Artifact Noise:**  
       Images may include body hair, air bubbles, ruler marks, or dark vignetting without automated DullRazor hair removal.
    4. **Resolution Downsampling:**  
       Resizing from $600 \\times 450$ to $224 \\times 224$ compresses fine dots, streaks, and delicate pigment reticulation.
    """
)

render_footer()
