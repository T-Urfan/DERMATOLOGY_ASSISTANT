"""
Dermatology Assistant: Skin Lesion Classification and Risk Assessment System
Streamlit Main Application Entry Point

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import sys
from pathlib import Path
import streamlit as st

# Configure page layout and metadata
st.set_page_config(
    page_title="Dermatology Assistant | AI2002",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui_components import (
    load_custom_css,
    render_header,
    render_disclaimer,
    render_supported_categories_grid,
)
from src.config import BEST_MODEL_CHECKPOINT

# Load custom medical stylesheet
load_custom_css()

# Sidebar branding & navigation assistance
with st.sidebar:
    st.markdown("### 🩺 **Dermatology Assistant**")
    st.markdown(
        """
        <div style="font-size: 0.85rem; color: #475569; margin-bottom: 1rem;">
            <strong>Course:</strong> AI2002 Artificial Intelligence<br>
            <strong>Term:</strong> Fall 2026<br>
            <strong>Institution:</strong> FAST-NUCES
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("#### 📌 **Application Navigation**")
    st.markdown(
        """
        - **🏠 Home / Dashboard**
        - **[🔬 Skin Lesion Analysis](pages/1_🔬_Lesion_Analysis.py)**
        - **[📘 Model Architecture](pages/2_📘_Model_Information.py)**
        - **[📊 Model Evaluation](pages/3_📊_Model_Performance.py)**
        - **[ℹ️ About & Team](pages/4_ℹ️_About_Project.py)**
        """
    )
    st.markdown("---")
    
    # Model Status Check in Sidebar
    if BEST_MODEL_CHECKPOINT.exists():
        st.success("🟢 **Model Engine:** MobileNetV2 Active (`best_model.pth`)")
    else:
        st.error("🔴 **Model Engine:** Checkpoint missing")

    st.markdown(
        """
        <div style="font-size: 0.75rem; color: #64748b; margin-top: 1.5rem;">
            Academic Prototype v1.0.0<br>
            HAM10000 7-Class Transfer Learning
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------------------
# 1. HERO HEADER & BRANDING
# ------------------------------------------------------------------------------
render_header(
    title="Dermatology Assistant",
    subtitle="Deep Learning-Based Dermatoscopic Skin Lesion Screening & Risk Stratification System",
    badge_text="AI2002 Project | FAST-NUCES Fall 2026",
)

# ------------------------------------------------------------------------------
# 2. MANDATORY EDUCATIONAL & MEDICAL DISCLAIMER
# ------------------------------------------------------------------------------
render_disclaimer()

# ------------------------------------------------------------------------------
# 3. EXECUTIVE OVERVIEW & CALL TO ACTION
# ------------------------------------------------------------------------------
col_intro, col_cta = st.columns([2, 1])

with col_intro:
    st.markdown("### 🔬 **Clinical Decision-Support Concept**")
    st.markdown(
        """
        The **Dermatology Assistant** is an intelligent computer vision system developed to evaluate 
        high-resolution dermatoscopic skin images across seven diagnostic lesion categories. Powered by a 
        fine-tuned **MobileNetV2** deep neural network, the system extracts subtle pigment networks, 
        vascular structures, and structural boundaries to output multi-class probabilities alongside a 
        structured clinical referral recommendation.
        
        This system was engineered as part of the **AI2002 Artificial Intelligence** curriculum at 
        **FAST-NUCES**, adhering strictly to ethical AI guidelines, zero-data leakage validation protocols, 
        and transparent clinical risk stratification.
        """
    )

with col_cta:
    st.markdown("### 🚀 **Ready to Begin?**")
    st.markdown(
        """
        Upload a dermatoscopic photograph to evaluate diagnostic probabilities across the 7 HAM10000 classes.
        """
    )
    if st.button("👉 Start Skin Lesion Analysis", use_container_width=True, type="primary"):
        st.switch_page("pages/1_🔬_Lesion_Analysis.py")

st.markdown("---")

# ------------------------------------------------------------------------------
# 4. HOW THE SYSTEM WORKS (3-STEP PIPELINE)
# ------------------------------------------------------------------------------
st.markdown("### ⚙️ **How the Evaluation Pipeline Works**")

step1, step2, step3 = st.columns(3)

with step1:
    st.markdown(
        """
        <div class="clinical-card">
            <div style="font-size: 1.8rem; margin-bottom: 0.5rem;">📸</div>
            <h4 style="color: #0f2942; margin-bottom: 0.5rem;">1. Image Ingestion & QA</h4>
            <p style="font-size: 0.9rem; color: #475569; line-height: 1.5;">
                The user uploads a JPG, JPEG, or PNG photograph. The system verifies file dimensions, 
                detects corruption, and normalizes the image to 224×224 RGB tensors using ImageNet statistics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with step2:
    st.markdown(
        """
        <div class="clinical-card">
            <div style="font-size: 1.8rem; margin-bottom: 0.5rem;">🧠</div>
            <h4 style="color: #0f2942; margin-bottom: 0.5rem;">2. Deep Feature Extraction</h4>
            <p style="font-size: 0.9rem; color: #475569; line-height: 1.5;">
                MobileNetV2's inverted residual bottleneck layers extract fine-grained morphological 
                and vascular features, passing logits through a 7-class softmax distribution.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with step3:
    st.markdown(
        """
        <div class="clinical-card">
            <div style="font-size: 1.8rem; margin-bottom: 0.5rem;">📋</div>
            <h4 style="color: #0f2942; margin-bottom: 0.5rem;">3. Risk Triage & Referral</h4>
            <p style="font-size: 0.9rem; color: #475569; line-height: 1.5;">
                Predictions are mapped transparently into High-Priority Referral (Melanoma, BCC, AKIEC) 
                or Routine Care. Ambiguous predictions are flagged as uncertain to safeguard patient health.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# 5. SEVEN SUPPORTED LESION CATEGORIES
# ------------------------------------------------------------------------------
st.markdown("### 🗂️ **Supported Diagnostic Lesion Categories**")
st.markdown(
    """
    The classifier was trained on the landmark **HAM10000 ("Human Against Machine with 10,000 training images")** 
    dataset, spanning seven distinct cutaneous neoplasms and dermatological conditions:
    """
)

render_supported_categories_grid()

st.markdown("---")

# ------------------------------------------------------------------------------
# 6. FOOTER
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div style="text-align: center; color: #64748b; font-size: 0.85rem; padding: 1.5rem 0;">
        National University of Computer and Emerging Sciences (FAST-NUCES) | AI2002 Artificial Intelligence<br>
        Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)<br>
        Strictly for educational demonstration and academic research.
    </div>
    """,
    unsafe_allow_html=True,
)
