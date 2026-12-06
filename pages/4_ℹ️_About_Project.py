"""
Project Information, Course Credentials & Team Credits.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import PIL
import plotly
import matplotlib
import torch
import torchvision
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
    render_footer,
)

st.set_page_config(
    page_title="About Project | DermAssist AI",
    page_icon="ℹ️",
    layout="wide",
)

load_custom_css()
render_sidebar()
render_top_navbar(active_page="about")

render_header(
    title="About DermAssist AI",
    subtitle="Lesion-grouped MobileNetV2 triage system built for AI2002 at FAST-NUCES Islamabad.",
    badge_text="AI2002 · Fall 2026",
)
render_disclaimer()

# ------------------------------------------------------------------------------
# 1. PROJECT SNAPSHOT TILES
# ------------------------------------------------------------------------------
render_section_heading("Project Snapshot", "aperture")

p1, p2, p3, p4 = st.columns(4, gap="small")
snapshot_tiles = [
    (p1, "AI2002", "Course", "Artificial Intelligence · Fall 2026"),
    (p2, "FAST-NUCES", "Institution", "Islamabad Campus"),
    (p3, "Path A", "Track", "End-to-end deployed AI system"),
    (p4, "77 + 23", "Verified Tests", "Pytest unit/edge + QA suite"),
]
for col, val, lbl, sub in snapshot_tiles:
    with col:
        st.markdown(
            f'<div class="spec-tile">'
            f'<div class="spec-tile-val">{val}</div>'
            f'<div class="spec-tile-lbl">{lbl}</div>'
            f'<div class="spec-tile-sub">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("---")

# ------------------------------------------------------------------------------
# 2. PROJECT TEAM CARDS
# ------------------------------------------------------------------------------
render_section_heading("Project Team", "users")

col_m1, col_m2, col_m3 = st.columns(3, gap="medium")

team = [
    (
        col_m1,
        "AM",
        "Abdullah Mohzar",
        "24i3124",
        ["MobileNetV2", "Training Engine", "Pipeline"],
    ),
    (
        col_m2,
        "SS",
        "Sarim Saeed",
        "24i3069",
        ["Data Splits", "Zero Leakage", "Statistics"],
    ),
    (
        col_m3,
        "TU",
        "Taaha Urfan",
        "24i3083",
        ["Evaluation", "Triage Logic", "Streamlit UI"],
    ),
]

for col, initials, name, roll, chips in team:
    with col:
        chips_html = "".join(f'<span class="meta-chip">{chip}</span>' for chip in chips)
        st.markdown(
            f'<div class="clinical-card" style="border-top: 3px solid #0d9488;">'
            f'<div style="display:flex; align-items:center; gap:0.75rem; margin-bottom:0.55rem;">'
            f'<div class="abcde-letter" style="width:40px; height:40px; font-size:0.95rem;">{initials}</div>'
            f'<div><div class="step-card-title" style="margin:0;">{name}</div>'
            f'<div class="specimen-auc">Roll {roll} · FAST-NUCES</div></div>'
            f'</div>'
            f'<div class="chip-row">{chips_html}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("---")

# ------------------------------------------------------------------------------
# 3. RUNTIME TECHNOLOGY STACK
# ------------------------------------------------------------------------------
render_section_heading("Technology Stack", "cpu")

t1, t2, t3, t4 = st.columns(4, gap="small")
stack_cards = [
    (
        t1,
        "Deep Learning",
        f"PyTorch {torch.__version__}",
        f"Torchvision {torchvision.__version__} · MobileNetV2 · Grad-CAM",
    ),
    (
        t2,
        "Data & Imaging",
        f"Python {platform.python_version()}",
        f"Pandas {pd.__version__} · NumPy {np.__version__} · Pillow {PIL.__version__}",
    ),
    (
        t3,
        "Interactive UI",
        f"Streamlit {st.__version__}",
        f"Plotly {plotly.__version__} · Matplotlib {matplotlib.__version__} · 3D Canvas",
    ),
    (
        t4,
        "Deployment & QA",
        "Cloud + GitHub",
        '<a href="https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/" target="_blank">Live App</a> &bull; '
        '<a href="https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT" target="_blank">Repository</a>',
    ),
]
for col, lbl, val, sub in stack_cards:
    with col:
        st.markdown(
            f'<div class="spec-tile">'
            f'<div class="spec-tile-lbl" style="margin-top:0; color:#0d9488;">{lbl}</div>'
            f'<div class="spec-tile-val" style="font-size:1.18rem; margin-top:0.25rem;">{val}</div>'
            f'<div class="spec-tile-sub" style="margin-top:0.3rem;">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("---")

# ------------------------------------------------------------------------------
# 4. DATASET ATTRIBUTION
# ------------------------------------------------------------------------------
render_section_heading("Dataset Attribution", "shield")
st.markdown(
    '<div class="clinical-card">'
    '<div class="specimen-top">'
    '<span class="specimen-code" style="background:rgba(13,148,136,0.14); color:#0d9488;">HAM10000 · ISIC Archive</span>'
    '<span class="specimen-auc">CC BY-NC 4.0</span>'
    '</div>'
    '<div class="step-card-title" style="margin-top:0.15rem;">Tschandl, P., Rosendahl, C. &amp; Kittler, H. (2018)</div>'
    '<p class="step-card-desc" style="margin-top:0.2rem;">'
    '<em>The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.</em> '
    'Scientific Data 5, 180161 · '
    '<a href="https://doi.org/10.1038/sdata.2018.161" target="_blank">doi.org/10.1038/sdata.2018.161</a>'
    '</p>'
    '</div>',
    unsafe_allow_html=True,
)

render_footer()
