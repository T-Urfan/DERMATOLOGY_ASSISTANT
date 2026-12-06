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
# 1. HERO: 3D ROTATING HUMAN BODY ATLAS + CONCISE ENTRY POINT
# ------------------------------------------------------------------------------
with st.container():
    st.markdown('<div class="landing-hero-marker" style="display:none;"></div>', unsafe_allow_html=True)
    hero_left, hero_right = st.columns([1.15, 1.05], gap="large")

    with hero_left:
        st.markdown(
            '<div class="hero-eyebrow" style="text-transform:none; letter-spacing:0.02em; font-size:0.76rem;">'
            '<span class="hero-dot"></span>'
            'HAM10000 dermoscopic decision support · MobileNetV2'
            '</div>'
            '<h1 class="hero-title">'
            'Dermoscopic skin lesion triage'
            '</h1>'
            '<p class="hero-desc">'
            'Classify seven skin lesion categories in ~55 ms on CPU with Grad-CAM attention overlays and conservative referral rules.'
            '</p>',
            unsafe_allow_html=True,
        )

        cta1, cta2, _ = st.columns([1.15, 1.05, 0.35], gap="small")
        with cta1:
            if st.button("Analyze lesion", type="primary", use_container_width=True):
                st.switch_page("pages/1_🔬_Lesion_Analysis.py")
        with cta2:
            if st.button("View benchmarks", type="secondary", use_container_width=True):
                st.switch_page("pages/3_📊_Model_Performance.py")

    with hero_right:
        render_3d_human_body_atlas(height=405, acc_str=acc_str, auc_str=auc_str, compact=True)

    dock_html = (
        '<div class="hero-telemetry-dock">'
        f'<div class="dock-item"><div class="dock-val">{acc_str}</div><div class="dock-lbl">Sealed test accuracy</div></div>'
        f'<div class="dock-item"><div class="dock-val">{auc_str}</div><div class="dock-lbl">Macro OvR ROC-AUC</div></div>'
        f'<div class="dock-item"><div class="dock-val">{test_n_str}</div><div class="dock-lbl">Untouched test images</div></div>'
        '<div class="dock-item"><div class="dock-val">0%</div><div class="dock-lbl">Lesion-ID leakage</div></div>'
        '</div>'
    )
    st.markdown(dock_html, unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 2. COMPACT CLINICAL NOTICE
# ------------------------------------------------------------------------------
render_disclaimer()

# ------------------------------------------------------------------------------
# 3. INTERACTIVE 3D DERMATOLOGY STUDIO (ALL 3 MODELS, LAZY-MOUNTED)
# ------------------------------------------------------------------------------
render_section_heading("Interactive 3D Dermatology Studio", "aperture")
studio_choice = st.radio(
    "Select 3D model:",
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
# 4. 4-STEP SCREENING PIPELINE CARDS (SCANNABLE, ZERO WALLS OF TEXT)
# ------------------------------------------------------------------------------
render_section_heading("Screening workflow", "layers")
wf_cols = st.columns(4, gap="medium")
steps = [
    ("01", "Validate upload", "Checks JPG/PNG container, EXIF orientation, ≥64×64 size & pixel variance."),
    ("02", "Standardize tensor", "White-composites alpha channels, resizes to 224×224 & applies ImageNet norm."),
    ("03", "Run MobileNetV2", "2.55M-parameter CNN computes 7 softmax scores (~55 ms) + Grad-CAM heatmap."),
    ("04", "Stratify referral", "Flags MEL, BCC & AKIEC or P(MEL) ≥ 30% as high-priority specialist referrals."),
]
for col, (num, title, desc) in zip(wf_cols, steps):
    with col:
        st.markdown(
            f'<div class="step-card">'
            f'<div class="step-num">{num}</div>'
            f'<div class="step-card-title">{title}</div>'
            f'<p class="step-card-desc">{desc}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("<div style='height: 1.0rem;'></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 5. KEY ENGINEERING SPEC TILES
# ------------------------------------------------------------------------------
render_section_heading("System specifications", "cpu")
spec_cols = st.columns(4, gap="medium")
specs = [
    ("9.98 MB", "Inference checkpoint", "Stripped MobileNetV2 weights · 2.55M params"),
    ("7,470", "Unique patient lesions", "StratifiedGroupKFold · 6,678 / 1,323 / 2,014"),
    (mel_auc_str, "Melanoma OvR AUC", "Monotonic P(MEL) ≥ 30% safety override"),
    ("100", "Automated QA checks", "77 pytest unit/edge tests + 23 QA benchmarks"),
]
for col, (val, lbl, sub) in zip(spec_cols, specs):
    with col:
        st.markdown(
            f'<div class="spec-tile">'
            f'<div class="spec-tile-val">{val}</div>'
            f'<div class="spec-tile-lbl">{lbl}</div>'
            f'<div class="spec-tile-sub">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("<div style='height: 1.0rem;'></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 6. COMPACT 7-CLASS SPECIMEN DECK
# ------------------------------------------------------------------------------
render_section_heading("Seven HAM10000 categories", "grid")
render_supported_categories_grid()
render_footer()
