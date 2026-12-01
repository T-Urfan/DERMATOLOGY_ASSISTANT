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
    title="About the Project",
    subtitle="AI2002 Artificial Intelligence Semester Project | FAST-NUCES Fall 2026",
    badge_text="Academic Research & Development",
)
render_disclaimer()

# ------------------------------------------------------------------------------
# 1. PROJECT OVERVIEW
# ------------------------------------------------------------------------------
st.markdown("## 🎯 **Project Scope & Mission**")
st.markdown(
    """
    <div class="clinical-card">
        <p style="font-size: 0.96rem; color: #334155; line-height: 1.65; margin: 0;">
            The <strong>Dermatology Assistant: Skin Lesion Classification and Risk Assessment System</strong> is an
            artificial intelligence software engineering project developed under <strong>AI2002 (Artificial Intelligence)</strong>
            at the <strong>National University of Computer and Emerging Sciences (FAST-NUCES)</strong> during Fall 2026.
            By combining lightweight MobileNetV2 transfer learning with lesion-grouped data splitting, Grad-CAM visual attention,
            and transparent clinical referral triage, it demonstrates responsible healthcare AI engineering.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")

# ------------------------------------------------------------------------------
# 2. GROUP MEMBERS & CREDENTIALS
# ------------------------------------------------------------------------------
st.markdown("## 👥 **Project Team & Contributors**")

col_m1, col_m2, col_m3 = st.columns(3, gap="medium")

team = [
    (col_m1, "Abdullah Mohzar", "24i3124", "Model Architecture, Training Engine & Pipeline Integration"),
    (col_m2, "Sarim Saeed", "24i3069", "Data Engineering, Zero-Leakage Splitting & Statistical Analysis"),
    (col_m3, "Taaha Urfan", "24i3083", "Evaluation Framework, Clinical Triage Logic & Streamlit UI"),
]

for col, name, roll, role in team:
    with col:
        st.markdown(
            f"""
            <div class="clinical-card" style="text-align: center; border-top: 3px solid #0d9488;">
                <div style="font-size: 2.1rem; margin-bottom: 0.45rem;">👨‍💻</div>
                <h4 style="color: #0f2942; margin: 0 0 0.35rem 0;">{name}</h4>
                <div class="badge-tag badge-routine" style="margin-bottom: 0.75rem;">Roll: {roll}</div>
                <p style="font-size: 0.85rem; color: #475569; line-height: 1.5; margin: 0;">
                    <strong>FAST-NUCES Islamabad</strong><br>{role}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("---")

# ------------------------------------------------------------------------------
# 3. RUNTIME VERIFIED TECHNOLOGY STACK
# ------------------------------------------------------------------------------
st.markdown("## 🛠️ **Technology Stack (Runtime Environment)**")

tech_col1, tech_col2 = st.columns(2, gap="medium")

with tech_col1:
    st.markdown(
        f"""
        <div class="clinical-card">
            <h4 style="color: #0f2942; margin: 0 0 0.75rem 0;">Core AI & Machine Learning</h4>
            <ul style="font-size: 0.9rem; color: #475569; line-height: 1.65; margin: 0;">
                <li><strong>Python Runtime:</strong> {platform.python_version()}</li>
                <li><strong>Deep Learning:</strong> PyTorch {torch.__version__} (Torchvision {torchvision.__version__})</li>
                <li><strong>Architecture:</strong> MobileNetV2 (ImageNet1K V2 Pretrained, 2.55M params)</li>
                <li><strong>Transfer Learning:</strong> Two-Stage Fine-Tuning + Grad-CAM Saliency</li>
                <li><strong>Data Stack:</strong> Pandas {pd.__version__}, NumPy {np.__version__}, Pillow {PIL.__version__}</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tech_col2:
    st.markdown(
        f"""
        <div class="clinical-card">
            <h4 style="color: #0f2942; margin: 0 0 0.75rem 0;">Web Application & Visualization</h4>
            <ul style="font-size: 0.9rem; color: #475569; line-height: 1.65; margin: 0;">
                <li><strong>Web Framework:</strong> Streamlit {st.__version__}</li>
                <li><strong>Interactive Charts:</strong> Plotly {plotly.__version__}</li>
                <li><strong>Static Graphics:</strong> Matplotlib {matplotlib.__version__}</li>
                <li><strong>Design System:</strong> Custom Clinical CSS (Plus Jakarta Sans, Inter, Navy &amp; Teal)</li>
                <li><strong>Quality Assurance:</strong> Automated Unit &amp; QA Suite (<code>unittest</code> + <code>run_qa_tests.py</code>)</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# 4. DATASET & CITATIONS
# ------------------------------------------------------------------------------
st.markdown("## 📚 **Dataset Attribution & Citations**")
st.markdown(
    """
    The training, validation, and test partitions were sourced from the official **HAM10000 Dataset**:

    > **Reference Citation:**  
    > Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*. Sci Data 5, 180161 (2018). [https://doi.org/10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)

    The images were made available through the **International Skin Imaging Collaboration (ISIC)** Archive
    under the Creative Commons Attribution-NonCommercial 4.0 International License.
    """
)

render_footer()
