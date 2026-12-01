"""
Project Information, Course Credentials & Team Credits.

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
    render_header,
    render_disclaimer,
)

st.set_page_config(
    page_title="About Project | Dermatology Assistant",
    page_icon="ℹ️",
    layout="wide",
)

load_custom_css()

# Header
render_header(
    title="About the Project",
    subtitle="AI2002 Artificial Intelligence Semester Project | FAST-NUCES Fall 2026",
    badge_text="Academic Research & Development",
)

# Mandatory Disclaimer
render_disclaimer()

# ------------------------------------------------------------------------------
# 1. PROJECT OVERVIEW
# ------------------------------------------------------------------------------
st.markdown("## 🎯 **Project Scope & Mission**")
st.markdown(
    """
    The **Dermatology Assistant: Skin Lesion Classification and Risk Assessment System** is an undergraduate 
    artificial intelligence engineering capstone project developed under **AI2002 (Artificial Intelligence)** 
    at the **National University of Computer and Emerging Sciences (FAST-NUCES)** during the **Fall 2026** semester.
    
    Skin cancer constitutes one of the most widespread oncological challenges globally. Melanoma accounts for the 
    vast majority of skin cancer mortalities despite being almost entirely curable if excised early. The primary 
    objective of this system is to explore how lightweight deep convolutional neural networks (specifically MobileNetV2) 
    can perform multi-class dermatoscopic screening and provide transparent, risk-stratified referral assistance.
    """
)

st.markdown("---")

# ------------------------------------------------------------------------------
# 2. GROUP MEMBERS & CREDENTIALS
# ------------------------------------------------------------------------------
st.markdown("## 👥 **Project Team & Contributors**")

col_m1, col_m2, col_m3 = st.columns(3)

with col_m1:
    st.markdown(
        """
        <div class="clinical-card" style="text-align: center;">
            <div style="font-size: 2.2rem; margin-bottom: 0.5rem;">👨‍💻</div>
            <h4 style="color: #0f2942; margin-bottom: 0.25rem;">Abdullah Mohzar</h4>
            <div class="badge-tag badge-routine" style="margin-bottom: 0.75rem;">Roll: 24i3124</div>
            <p style="font-size: 0.85rem; color: #475569; line-height: 1.5;">
                FAST-NUCES Islamabad<br>
                Model Architecture, Training Engine & Pipeline Integration
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_m2:
    st.markdown(
        """
        <div class="clinical-card" style="text-align: center;">
            <div style="font-size: 2.2rem; margin-bottom: 0.5rem;">👨‍💻</div>
            <h4 style="color: #0f2942; margin-bottom: 0.25rem;">Sarim Saeed</h4>
            <div class="badge-tag badge-routine" style="margin-bottom: 0.75rem;">Roll: 24i3069</div>
            <p style="font-size: 0.85rem; color: #475569; line-height: 1.5;">
                FAST-NUCES Islamabad<br>
                Data Engineering, Zero-Leakage Splitting & Statistical Analysis
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_m3:
    st.markdown(
        """
        <div class="clinical-card" style="text-align: center;">
            <div style="font-size: 2.2rem; margin-bottom: 0.5rem;">👨‍💻</div>
            <h4 style="color: #0f2942; margin-bottom: 0.25rem;">Taaha Urfan</h4>
            <div class="badge-tag badge-routine" style="margin-bottom: 0.75rem;">Roll: 24i3083</div>
            <p style="font-size: 0.85rem; color: #475569; line-height: 1.5;">
                FAST-NUCES Islamabad<br>
                Evaluation Framework, Clinical Triage Logic & Streamlit UI
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# 3. TECHNOLOGIES & TOOLS USED
# ------------------------------------------------------------------------------
st.markdown("## 🛠️ **Technology Stack**")

tech_col1, tech_col2 = st.columns(2)

with tech_col1:
    st.markdown(
        """
        <div class="clinical-card">
            <h4 style="color: #0f2942; margin-bottom: 0.75rem;">Core AI & Machine Learning</h4>
            <ul style="font-size: 0.9rem; color: #475569; line-height: 1.6;">
                <li><strong>Language:</strong> Python 3.12 (x86_64)</li>
                <li><strong>Deep Learning Engine:</strong> PyTorch 2.15 (Torchvision 0.29)</li>
                <li><strong>Architecture:</strong> MobileNetV2 (ImageNet Pretrained)</li>
                <li><strong>Transfer Learning:</strong> Two-Stage (Frozen Head + Full Fine-Tuning)</li>
                <li><strong>Optimization:</strong> AdamW + Cosine Annealing Learning Rate Scheduler</li>
                <li><strong>Data Processing:</strong> Pandas 3.1, NumPy 2.5, Pillow (PIL) 13.0</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tech_col2:
    st.markdown(
        """
        <div class="clinical-card">
            <h4 style="color: #0f2942; margin-bottom: 0.75rem;">Web Application & Visualization</h4>
            <ul style="font-size: 0.9rem; color: #475569; line-height: 1.6;">
                <li><strong>Web Framework:</strong> Streamlit 1.67</li>
                <li><strong>Interactive Charts:</strong> Plotly 7.2</li>
                <li><strong>Static Graphics:</strong> Matplotlib 3.11</li>
                <li><strong>Design System:</strong> Custom Medical CSS (Soft Blue, Navy, Teal)</li>
                <li><strong>State Management:</strong> Streamlit Session State & Resource Caching</li>
                <li><strong>Testing Framework:</strong> Python Standard Library <code>unittest</code></li>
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
    The training and test partitions were sourced from the official **HAM10000 Dataset**:
    
    > **Reference Citation:**  
    > Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*. Sci Data 5, 180161 (2018). [https://doi.org/10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)
    
    The images were made available through the **International Skin Imaging Collaboration (ISIC)** Archive 
    under the Creative Commons Attribution-NonCommercial 4.0 International License.
    """
)
