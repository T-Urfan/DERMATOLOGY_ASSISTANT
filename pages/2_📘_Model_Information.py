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
    render_disclaimer,
    render_supported_categories_grid,
    render_footer,
)

st.set_page_config(
    page_title="Model Architecture | DermAssist AI",
    page_icon="📘",
    layout="wide",
)

load_custom_css()
render_sidebar()
render_top_navbar(active_page="info")

# Header
render_header(
    title="Model Architecture & Methodology",
    subtitle="Technical Specifications of MobileNetV2, Transfer Learning & Data Preprocessing",
    badge_text="AI2002 Deep Learning Architecture",
)

# Mandatory Disclaimer
render_disclaimer()

# ------------------------------------------------------------------------------
# 1. ARCHITECTURE OVERVIEW
# ------------------------------------------------------------------------------
st.markdown("## 🧠 **1. Neural Network Architecture: MobileNetV2**")

col_arch1, col_arch2 = st.columns([1.2, 0.8], gap="large")

with col_arch1:
    st.markdown(
        """
        The **Dermatology Assistant** employs **MobileNetV2** (Sandler et al., 2018), a state-of-the-art 
        lightweight convolutional neural network optimized for high representational efficiency and edge deployment.
        
        ### Key Architectural Innovations:
        1. **Inverted Residual Blocks:** Unlike traditional ResNets where skip connections link high-dimensional 
           feature maps, MobileNetV2 connects low-dimensional bottleneck layers, significantly lowering memory consumption.
        2. **Depthwise Separable Convolutions:** Standard $3 \\times 3$ convolutions are factorized into:
           - A **depthwise convolution** applying a single filter per input channel.
           - A **pointwise ($1 \\times 1$) convolution** linearly combining channel outputs.
           - This reduces computational complexity by approximately $8\\times$ to $9\\times$ with minimal loss in accuracy.
        3. **Linear Bottlenecks:** Non-linear activation functions (ReLU6) are omitted in the narrow bottleneck layers 
           to preserve manifold representations and prevent manifold collapse.
        """
    )

with col_arch2:
    st.markdown(
        """
        <div class="clinical-card">
            <h4 style="color: #0f2942; margin-bottom: 0.75rem;">⚙️ Architecture Specifications</h4>
            <ul style="font-size: 0.9rem; color: #475569; line-height: 1.6; padding-left: 1.2rem;">
                <li><strong>Base Model:</strong> MobileNetV2 (ImageNet Pretrained)</li>
                <li><strong>Input Dimensions:</strong> 3 × 224 × 224 RGB</li>
                <li><strong>Feature Extractor:</strong> 1,280-dim bottleneck output</li>
                <li><strong>Custom Head:</strong> Dropout(0.3) → Linear(1280, 256) → BatchNorm1d → ReLU → Linear(256, 7)</li>
                <li><strong>Parameter Count:</strong> ~3.5 Million Parameters</li>
                <li><strong>Target Classes:</strong> 7 Cutaneous Neoplasms</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# 2. TWO-STAGE TRANSFER LEARNING STRATEGY
# ------------------------------------------------------------------------------
st.markdown("## 🔄 **2. Two-Stage Transfer Learning Protocol**")

st.markdown(
    """
    To adapt the generalized ImageNet visual representations to dermatoscopic micro-structures without 
    destroying pretrained weights, a structured **Two-Stage Fine-Tuning Strategy** was implemented:
    """
)

col_s1, col_s2 = st.columns(2)

with col_s1:
    st.markdown(
        """
        <div class="clinical-card" style="border-left: 5px solid #0d9488;">
            <h4 style="color: #0f2942;">Stage 1: Classifier Warmup (Frozen Backbone)</h4>
            <p style="font-size: 0.9rem; color: #475569; line-height: 1.5;">
                <strong>Objective:</strong> Stabilize newly initialized classification head.<br>
                <strong>Backbone Status:</strong> 100% Frozen (gradient updates disabled).<br>
                <strong>Trainable Layers:</strong> Custom linear classification head only.<br>
                <strong>Optimizer & LR:</strong> AdamW (Learning Rate: 5e-4 to 1e-4).<br>
                <strong>Benefit:</strong> Prevents catastrophic forgetting of general ImageNet edge and texture detectors.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_s2:
    st.markdown(
        """
        <div class="clinical-card" style="border-left: 5px solid #0f2942;">
            <h4 style="color: #0f2942;">Stage 2: End-to-End Fine-Tuning (Unfrozen Backbone)</h4>
            <p style="font-size: 0.9rem; color: #475569; line-height: 1.5;">
                <strong>Objective:</strong> Adapt high-level convolutional kernels to dermoscopic features.<br>
                <strong>Backbone Status:</strong> Entire backbone unfrozen.<br>
                <strong>Trainable Layers:</strong> Full network end-to-end.<br>
                <strong>Optimizer & LR:</strong> AdamW with reduced learning rate (1e-5 to 1e-6).<br>
                <strong>Regularization:</strong> Weight decay (1e-4) + Cosine Annealing scheduler.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# 3. DATASET & PREPROCESSING PIPELINE
# ------------------------------------------------------------------------------
st.markdown("## 📊 **3. Dataset & Preprocessing Pipeline**")

col_data, col_prep = st.columns([1, 1], gap="large")

with col_data:
    st.markdown("### 🗄️ **The HAM10000 Dataset**")
    st.markdown(
        """
        The **HAM10000 ("Human Against Machine with 10,000 training images")** dataset was compiled by the 
        Medical University of Vienna and the skin cancer hub of Queensland, Australia:
        - **Total Images:** 10,015 dermatoscopic photographs.
        - **Unique Lesions:** 7,470 unique lesion identifiers (`lesion_id`).
        - **Ground Truth Verification:** Histopathology (53.3%), follow-up dermoscopy (37.0%), expert consensus (9.0%).
        - **Data Partitioning:** Train ($N=6{,}678$), Validation ($N=1{,}323$), Test ($N=2{,}014$) 
          via `StratifiedGroupKFold` grouped strictly by patient `lesion_id` to enforce **zero data leakage**.
        """
    )

with col_prep:
    st.markdown("### 🔬 **Image Preprocessing & Normalization**")
    st.markdown(
        """
        Before tensor evaluation, every image undergoes deterministic preprocessing:
        1. **Format & Integrity Check:** Verification that the file is an uncorrupted RGB image.
        2. **Spatial Rescaling:** Bicubic interpolation resizing to $224 \\times 224$ pixels.
        3. **Tensor Conversion:** Conversion from $[0, 255]$ uint8 to $[0.0, 1.0]$ float32 tensors.
        4. **ImageNet Standardization:** Channel-wise standardization:
           $$\\mu = [0.485, 0.456, 0.406], \\quad \\sigma = [0.229, 0.224, 0.225]$$
        """
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# 4. SUPPORTED CLASSES
# ------------------------------------------------------------------------------
st.markdown("## 🗂️ **4. Seven Target Diagnostic Categories**")
render_supported_categories_grid()

st.markdown("---")

# ------------------------------------------------------------------------------
# 5. MODEL LIMITATIONS & ACADEMIC TRANSPARENCY
# ------------------------------------------------------------------------------
st.markdown("## ⚠️ **5. Technical Limitations & Sources of Error**")

st.markdown(
    """
    In compliance with ethical AI principles and the university evaluation rubric, the following 
    technical limitations are explicitly acknowledged:
    
    1. **Class Imbalance Impact:**  
       The dataset is heavily dominated by benign Melanocytic Nevi (67% of cases). In baseline transfer 
       learning runs with inverse frequency weighting, extreme penalties can cause loss gradients to collapse 
       toward rare categories unless stabilized with Focal Loss.
    2. **Two-Stage GPU Transfer Learning:**  
       The deployed checkpoint (`best_model.pth`) was trained for 25 epochs on an NVIDIA T4 GPU over all 10,015 
       real HAM10000 dermoscopic images using smoothed class weights and label smoothing (0.05), achieving 
       81.88% test accuracy and 0.9469 Macro ROC-AUC.
    3. **Dermoscopic Artifact Noise:**  
       Clinical images frequently contain skin hairs, air bubbles, ruler calibration markers, and dark vignetting. 
       Without synthetic artifact augmentation (e.g. DullRazor algorithm), deep models may latch onto confounding non-lesional features.
    4. **Resolution Downsampling:**  
       Downsampling from original $600 \\times 450$ resolution to $224 \\times 224$ discards fine micro-structures 
       (such as subtle dots/globules $<0.1$ mm and delicate pigment networks).
    """
)
render_footer()
