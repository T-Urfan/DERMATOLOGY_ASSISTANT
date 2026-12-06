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
    subtitle="AI2002 Artificial Intelligence Semester Project | FAST-NUCES Islamabad • Fall 2026",
    badge_text="Academic Research & Development",
)
render_disclaimer()

# ------------------------------------------------------------------------------
# 1. PROJECT OVERVIEW
# ------------------------------------------------------------------------------
render_section_heading("Project Scope & Engineering Mission", "aperture")
st.markdown(
    '<div class="clinical-card">'
    '<p style="font-size: 0.96rem; color: #334155; line-height: 1.68; margin: 0;">'
    'The <strong>Dermatology Assistant (DermAssist AI)</strong> is an AI2002 software engineering project developed at the '
    '<strong>National University of Computer and Emerging Sciences (FAST-NUCES)</strong> during Fall 2026. '
    'By pairing lightweight MobileNetV2 transfer learning with lesion-grouped data splitting, Grad-CAM visual attention, '
    'and responsible non-diagnostic guidance cues, it demonstrates transparent clinical decision-support software.'
    '</p>'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown("---")

# ------------------------------------------------------------------------------
# 2. GROUP MEMBERS & CREDENTIALS
# ------------------------------------------------------------------------------
render_section_heading("Project Team & Contributors", "users")

col_m1, col_m2, col_m3 = st.columns(3, gap="medium")

team = [
    (col_m1, "Abdullah Mohzar", "24i3124", "Model Architecture, Training Engine & Pipeline Integration"),
    (col_m2, "Sarim Saeed", "24i3069", "Data Engineering, Zero-Leakage Splitting & Statistical Analysis"),
    (col_m3, "Taaha Urfan", "24i3083", "Evaluation Framework, Clinical Triage Logic & Streamlit UI/UX"),
]

user_svg = '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>'

for col, name, roll, role in team:
    with col:
        html = (
            '<div class="clinical-card" style="text-align: center; border-top: 3px solid #0d9488;">'
            f'<div style="display:inline-flex; align-items:center; justify-content:center; width:46px; height:46px; border-radius:12px; background:rgba(13,148,136,0.1); color:#0d9488; margin-bottom:0.65rem;">{user_svg}</div>'
            f'<h4 style="color: #0f2942; margin: 0 0 0.35rem 0;">{name}</h4>'
            f'<div class="badge-tag badge-routine" style="margin-bottom: 0.75rem;">Roll: {roll}</div>'
            '<p style="font-size: 0.85rem; color: #475569; line-height: 1.5; margin: 0;">'
            f'<strong>FAST-NUCES Islamabad</strong><br>{role}'
            '</p>'
            '</div>'
        )
        st.markdown(html, unsafe_allow_html=True)

st.markdown("---")

# ------------------------------------------------------------------------------
# 3. RUNTIME VERIFIED TECHNOLOGY STACK
# ------------------------------------------------------------------------------
render_section_heading("Technology Stack (Runtime Environment)", "cpu")

tech_col1, tech_col2 = st.columns(2, gap="medium")

with tech_col1:
    st.markdown(
        '<div class="clinical-card">'
        '<h4 style="color: #0f2942; margin: 0 0 0.75rem 0;">Core AI &amp; Machine Learning</h4>'
        '<ul style="font-size: 0.9rem; color: #475569; line-height: 1.65; margin: 0;">'
        f'<li><strong>Python Runtime:</strong> <code>{platform.python_version()}</code></li>'
        f'<li><strong>Deep Learning:</strong> PyTorch <code>{torch.__version__}</code> (Torchvision <code>{torchvision.__version__}</code>)</li>'
        '<li><strong>Architecture:</strong> MobileNetV2 (ImageNet1K V2 Pretrained, 2.55M params)</li>'
        '<li><strong>Transfer Learning:</strong> Two-Stage Fine-Tuning + Grad-CAM Saliency</li>'
        f'<li><strong>Data Stack:</strong> Pandas <code>{pd.__version__}</code>, NumPy <code>{np.__version__}</code>, Pillow <code>{PIL.__version__}</code></li>'
        '</ul>'
        '</div>',
        unsafe_allow_html=True,
    )

with tech_col2:
    st.markdown(
        '<div class="clinical-card">'
        '<h4 style="color: #0f2942; margin: 0 0 0.75rem 0;">Web Platform &amp; Visualization</h4>'
        '<ul style="font-size: 0.9rem; color: #475569; line-height: 1.65; margin: 0;">'
        f'<li><strong>Web Framework:</strong> Streamlit <code>{st.__version__}</code></li>'
        f'<li><strong>Interactive Charts:</strong> Plotly <code>{plotly.__version__}</code></li>'
        f'<li><strong>Static Graphics:</strong> Matplotlib <code>{matplotlib.__version__}</code></li>'
        '<li><strong>Design System:</strong> Custom CSS3 Scientific Lattice, SVG Vector Icons &amp; 3D Canvas Sphere</li>'
        '<li><strong>Quality Assurance:</strong> 75 Automated Pytest Unit/Edge-Case Tests &amp; 23 QA Suite Checks (100% Pass)</li>'
        '<li><strong>Live Deployment:</strong> <a href="https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/" target="_blank">Streamlit Community Cloud</a> &bull; <a href="https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT" target="_blank">GitHub Repo</a></li>'
        '</ul>'
        '</div>',
        unsafe_allow_html=True,
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# 4. DATASET & CITATIONS
# ------------------------------------------------------------------------------
render_section_heading("Dataset Attribution & Citations", "shield")
st.markdown(
    """
    The training, validation, and sealed test partitions originate from the official **HAM10000 Dataset**:

    > **Reference Citation:**  
    > Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*. Sci Data 5, 180161 (2018). [https://doi.org/10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)

    The images are made available through the **International Skin Imaging Collaboration (ISIC)** Archive
    under the Creative Commons Attribution-NonCommercial 4.0 International License.
    """
)

render_footer()
