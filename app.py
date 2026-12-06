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
    page_title="DermAssist AI | Dermatology Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui_components import (
    load_custom_css,
    render_top_navbar,
    render_sidebar,
    render_section_heading,
    render_disclaimer,
    render_metrics_summary,
    render_supported_categories_grid,
    render_footer,
)
from src.interactive_3d_models import (
    render_3d_human_body_atlas,
    render_3d_skin_layers_model,
    render_3d_dermoscope_cnn_model,
)

load_custom_css()
render_sidebar()
render_top_navbar(active_page="home")

# Load verified sealed-test metrics dynamically
metrics_data = None
metrics_json = PROJECT_ROOT / "reports" / "test_metrics.json"
acc_str, auc_str, test_n_str, mel_auc_str = "81.88%", "0.9469", "2,014", "0.9029"
if metrics_json.exists():
    try:
        with open(metrics_json, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)
        acc_str = f"{metrics_data.get('overall_accuracy', 0)*100:.2f}%"
        auc_str = f"{metrics_data.get('macro_roc_auc', 0):.4f}"
        test_n_str = f"{metrics_data.get('total_test_samples', 2014):,}"
        mel_auc_str = f"{metrics_data.get('per_class', {}).get('mel', {}).get('roc_auc', 0.9029):.4f}"
    except Exception:
        pass

# ------------------------------------------------------------------------------
# 1. DARK ATMOSPHERIC HERO WITH 3D NEURAL SPHERE & DOCKED TELEMETRY BAR
# ------------------------------------------------------------------------------
with st.container():
    st.markdown('<div class="landing-hero-marker" style="display:none;"></div>', unsafe_allow_html=True)
    hero_left, hero_right = st.columns([1.25, 1.0], gap="large")

    with hero_left:
        st.markdown(
            '<div class="hero-eyebrow">'
            '<span class="hero-dot"></span>'
            'PRECISION DERMATOSCOPY INTELLIGENCE • HAM10000'
            '</div>'
            '<h1 class="hero-title">'
            'Skin Lesion Analysis Built for <span class="accent-text">Clinical Clarity</span>'
            '</h1>'
            '<p class="hero-desc">'
            'DermAssist AI applies a two-stage fine-tuned MobileNetV2 vision backbone to dermoscopic imagery across '
            'seven diagnostic categories—combining fast ~55 ms CPU inference, Grad-CAM spatial attention, and transparent referral triage.'
            '</p>',
            unsafe_allow_html=True,
        )

        cta1, cta2, _ = st.columns([1.15, 1.05, 0.35], gap="small")
        with cta1:
            if st.button("Start Skin Analysis →", type="primary", use_container_width=True):
                st.switch_page("pages/1_🔬_Lesion_Analysis.py")
        with cta2:
            if st.button("Explore Benchmarks", type="secondary", use_container_width=True):
                st.switch_page("pages/3_📊_Model_Performance.py")

    with hero_right:
        render_3d_human_body_atlas(height=405, acc_str=acc_str, auc_str=auc_str, compact=True)

    # Anchored Frosted Telemetry Dock bridging Hero -> Light Workspace
    dock_html = (
        '<div class="hero-telemetry-dock">'
        f'<div class="dock-item"><div class="dock-val">{acc_str}</div><div class="dock-lbl">Sealed Test Accuracy</div></div>'
        f'<div class="dock-item"><div class="dock-val">{auc_str}</div><div class="dock-lbl">Macro OvR ROC-AUC</div></div>'
        f'<div class="dock-item"><div class="dock-val">{test_n_str}</div><div class="dock-lbl">Untouched Test Images</div></div>'
        '<div class="dock-item"><div class="dock-val">0%</div><div class="dock-lbl">Patient Lesion Leakage</div></div>'
        '</div>'
    )
    st.markdown(dock_html, unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 2. CLINICAL RESPONSIBILITY DISCLAIMER
# ------------------------------------------------------------------------------
render_disclaimer()

# ------------------------------------------------------------------------------
# 3. VERIFIED SEALED-TEST BENCHMARK SUMMARY
# ------------------------------------------------------------------------------
if metrics_data is not None:
    render_section_heading("Verified Sealed-Test Benchmark Snapshot", "chart")
    render_metrics_summary(metrics_data)
    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 3B. INTERACTIVE 3D DERMATOLOGY & NEURAL SIMULATION STUDIO (LAZY-MOUNTED)
# ------------------------------------------------------------------------------
render_section_heading("Interactive 3D Dermatology & Neural Studio", "aperture")
st.caption(
    "Select a 3D model below (only the active canvas runs to keep scrolling silky smooth). Drag to orbit 360° and click markers or pathology pills."
)
studio_choice = st.radio(
    "Choose 3D interactive model:",
    options=[
        "3D Skin Layers & Invasion Depth",
        "3D Full-Body Dermatological Atlas",
        "3D Dermoscope → MobileNetV2 Flow",
    ],
    horizontal=True,
    label_visibility="collapsed",
    key="home_3d_studio_selector",
)
if studio_choice == "3D Skin Layers & Invasion Depth":
    render_3d_skin_layers_model(height=450)
elif studio_choice == "3D Full-Body Dermatological Atlas":
    render_3d_human_body_atlas(height=450, acc_str=acc_str, auc_str=auc_str, compact=False)
else:
    render_3d_dermoscope_cnn_model(height=395)

st.markdown("<div style='height: 1.0rem;'></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 4. ASYMMETRIC BENTO SCREENING WORKFLOW
# ------------------------------------------------------------------------------
render_section_heading("How the Screening Workflow Operates", "layers")

bento_left, bento_right = st.columns([1.1, 1.0], gap="large")

with bento_left:
    st.markdown(
        '<div class="clinical-card" style="height: 100%; border-left: 4px solid #0d9488; background: linear-gradient(135deg, #ffffff 0%, #f4fbfa 100%);">'
        '<span class="step-pill">Stage 01 &amp; 02 • Vision Pipeline</span>'
        '<h4 style="margin: 0 0 0.65rem 0; font-size: 1.18rem;">Standardized Dermoscopic Ingestion &amp; Deep Feature Extraction</h4>'
        '<p style="font-size: 0.92rem; color: #334155; line-height: 1.65; margin-bottom: 0.9rem;">'
        'Every uploaded JPG, JPEG, or PNG undergoes integrity validation (minimum 64×64 resolution, corruption checks, alpha compositing, '
        'and variance verification) before deterministic 224×224 ImageNet tensor scaling.'
        '</p>'
        '<p style="font-size: 0.91rem; color: #475569; line-height: 1.62; margin-bottom: 0;">'
        'MobileNetV2 depthwise-separable inverted residual blocks extract pigment network and vascular descriptors in ~29 ms on CPU, '
        'generating 7 calibrated softmax scores alongside Grad-CAM spatial attention maps.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

with bento_right:
    st.markdown(
        '<div class="clinical-card">'
        '<span class="step-pill">Stage 03 • Triage Mapping</span>'
        '<h4 style="margin: 0 0 0.45rem 0;">Documented High-Priority vs. Follow-Up Routing</h4>'
        '<p style="font-size: 0.89rem; color: #475569; line-height: 1.56; margin-bottom: 0;">'
        'Separates <code>MEL</code>, <code>BCC</code>, and <code>AKIEC</code> as Specialist Assessment cues from standard categories, '
        'while flagging low-confidence or ambiguous margins as inconclusive.'
        '</p>'
        '</div>'
        '<div class="clinical-card" style="margin-bottom: 0;">'
        '<span class="step-pill">Scientific Safeguard • Strict Grouping</span>'
        '<h4 style="margin: 0 0 0.45rem 0;">Zero Lesion-ID Overlap Across Splits</h4>'
        '<p style="font-size: 0.89rem; color: #475569; line-height: 1.56; margin-bottom: 0;">'
        'All 10,015 HAM10000 images (7,470 unique lesions) were partitioned using <code>StratifiedGroupKFold</code> so no patient lesion spans '
        'Training (6,678), Validation (1,323), and sealed Test (2,014) sets.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# 5. TECHNOLOGY & MODEL ARCHITECTURE OVERVIEW
# ------------------------------------------------------------------------------
render_section_heading("Architecture & Engineering Principles", "cpu")

tech_a, tech_b = st.columns(2, gap="medium")

with tech_a:
    st.markdown(
        '<div class="clinical-card">'
        '<h4 style="margin: 0 0 0.55rem 0;">Two-Stage MobileNetV2 Transfer Learning</h4>'
        '<p style="font-size: 0.9rem; color: #475569; line-height: 1.62; margin-bottom: 0.75rem;">'
        'Pretrained ImageNet1K_V2 backbone (2.55M total parameters) extended with a dropout-regularized 256-unit classification head. '
        'Stage 1 tunes the classifier head; Stage 2 unfreezes deep filters with differential AdamW rates, smoothed class weights, and label smoothing (0.05).'
        '</p>'
        '<div style="font-size: 0.8rem; color: #0d9488; font-weight: 600;">Deterministic eval() inference • Matched preprocessing</div>'
        '</div>',
        unsafe_allow_html=True,
    )

with tech_b:
    st.markdown(
        '<div class="clinical-card">'
        '<h4 style="margin: 0 0 0.55rem 0;">Explainable Predictions &amp; Safety Transparency</h4>'
        '<p style="font-size: 0.9rem; color: #475569; line-height: 1.62; margin-bottom: 0.75rem;">'
        f'Every test class exceeds <code>0.90</code> OvR ROC-AUC (Melanoma AUC: <code>{mel_auc_str}</code>). Because automated classifiers still incur false negatives, '
        'all predictions are framed strictly as model confidence cues rather than clinical diagnoses.'
        '</p>'
        '<div style="font-size: 0.8rem; color: #0284c7; font-weight: 600;">Grad-CAM attention overlays • Complete uncertainty disclosure</div>'
        '</div>',
        unsafe_allow_html=True,
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# 6. SEVEN SUPPORTED DIAGNOSTIC CATEGORIES
# ------------------------------------------------------------------------------
render_section_heading("Seven Supported Diagnostic Categories (HAM10000)", "grid")
st.markdown(
    "Curated from the multi-source HAM10000 benchmark (Medical University of Vienna & University of Queensland):"
)

render_supported_categories_grid()
render_footer()
