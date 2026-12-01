"""
Dermatology Assistant: Skin Lesion Classification and Risk Assessment System
Streamlit Main Application Entry Point

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import json
import sys
from pathlib import Path
import streamlit as st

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
    render_sidebar,
    render_header,
    render_disclaimer,
    render_metrics_summary,
    render_supported_categories_grid,
    render_footer,
)

load_custom_css()
render_sidebar()

# ------------------------------------------------------------------------------
# 1. HERO HEADER & CLINICAL SAFETY NOTICE
# ------------------------------------------------------------------------------
render_header(
    title="Dermatology Assistant",
    subtitle="Deep Learning-Based Dermatoscopic Skin Lesion Screening & Risk Stratification System",
    badge_text="AI2002 Project | FAST-NUCES Fall 2026",
)
render_disclaimer()

# ------------------------------------------------------------------------------
# 2. LIVE VERIFIED BENCHMARK STRIP (LOADED FROM reports/test_metrics.json)
# ------------------------------------------------------------------------------
metrics_json = PROJECT_ROOT / "reports" / "test_metrics.json"
if metrics_json.exists():
    try:
        with open(metrics_json, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)
        st.markdown("### 📈 **Verified Sealed-Test Benchmark Snapshot**")
        render_metrics_summary(metrics_data)
        st.markdown("<br>", unsafe_allow_html=True)
    except Exception:
        pass

# ------------------------------------------------------------------------------
# 3. EXECUTIVE OVERVIEW & CALL TO ACTION
# ------------------------------------------------------------------------------
col_intro, col_cta = st.columns([1.65, 1.0], gap="large")

with col_intro:
    st.markdown(
        """
        <div class="clinical-card" style="height: 100%;">
            <h3 style="color: #0f2942; margin-top: 0;">🔬 Clinical Decision-Support Overview</h3>
            <p style="font-size: 0.96rem; color: #334155; line-height: 1.65;">
                The <strong>Dermatology Assistant</strong> evaluates dermatoscopic skin images across
                <strong>seven diagnostic lesion categories</strong> from the HAM10000 benchmark. Powered by a
                two-stage fine-tuned <strong>MobileNetV2</strong> neural network, it extracts pigment network
                morphology and vascular patterns to produce multi-class softmax probabilities, Grad-CAM
                visual attention heatmaps, and transparent referral triage flags.
            </p>
            <p style="font-size: 0.92rem; color: #475569; line-height: 1.6; margin-bottom: 0;">
                Engineered for <strong>AI2002 (Artificial Intelligence)</strong> at <strong>FAST-NUCES</strong>
                with strict zero-leakage lesion grouping (<code>lesion_id</code>) and explicit uncertainty safeguards.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_cta:
    st.markdown(
        """
        <div class="clinical-card" style="border-top: 4px solid #0d9488; background: linear-gradient(180deg, #ffffff 0%, #f0fdfa 100%);">
            <h3 style="color: #0f2942; margin-top: 0;">🚀 Start Clinical Screening</h3>
            <p style="font-size: 0.92rem; color: #475569; line-height: 1.55; margin-bottom: 1rem;">
                Upload a JPG/PNG dermoscopic image or pick one of our 7 real HAM10000 test samples for instant analysis.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("🔬 Launch Lesion Analysis", use_container_width=True, type="primary"):
        st.switch_page("pages/1_🔬_Lesion_Analysis.py")
    if st.button("📊 Explore Test Benchmarks", use_container_width=True, type="secondary"):
        st.switch_page("pages/3_📊_Model_Performance.py")

st.markdown("---")

# ------------------------------------------------------------------------------
# 4. HOW THE SYSTEM WORKS (3-STEP PIPELINE)
# ------------------------------------------------------------------------------
st.markdown("### ⚙️ **How the Screening Pipeline Works**")

step1, step2, step3 = st.columns(3, gap="medium")

with step1:
    st.markdown(
        """
        <div class="clinical-card">
            <span class="step-pill">Step 01 • Ingestion</span>
            <h4 style="color: #0f2942; margin: 0 0 0.5rem 0;">📸 Image Validation & Prep</h4>
            <p style="font-size: 0.9rem; color: #475569; line-height: 1.55; margin-bottom: 0;">
                Validates JPG/JPEG/PNG payloads, dimensions, alpha compositing, and pixel variance before
                resizing cleanly to normalized 224×224 RGB tensors.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with step2:
    st.markdown(
        """
        <div class="clinical-card">
            <span class="step-pill">Step 02 • Inference</span>
            <h4 style="color: #0f2942; margin: 0 0 0.5rem 0;">🧠 MobileNetV2 & Grad-CAM</h4>
            <p style="font-size: 0.9rem; color: #475569; line-height: 1.55; margin-bottom: 0;">
                Depthwise-separable convolutional blocks extract lesion textures in ~26 ms on CPU, outputting
                7 softmax probabilities plus visual attention heatmaps.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with step3:
    st.markdown(
        """
        <div class="clinical-card">
            <span class="step-pill">Step 03 • Triage</span>
            <h4 style="color: #0f2942; margin: 0 0 0.5rem 0;">📋 Transparent Risk Referral</h4>
            <p style="font-size: 0.9rem; color: #475569; line-height: 1.55; margin-bottom: 0;">
                Separates High-Priority categories (<code>MEL</code>, <code>BCC</code>, <code>AKIEC</code>) from routine
                lesions and explicitly flags low-confidence predictions as uncertain.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# 5. SEVEN SUPPORTED LESION CATEGORIES
# ------------------------------------------------------------------------------
st.markdown("### 🗂️ **Seven Supported Diagnostic Categories (HAM10000)**")
st.markdown(
    "The classifier spans all seven diagnostic categories curated by the Medical University of Vienna and University of Queensland:"
)

render_supported_categories_grid()
render_footer()
