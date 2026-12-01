"""
Skin Lesion Analysis & Real-Time Model Inference Dashboard.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import sys
from pathlib import Path
from PIL import Image
import streamlit as st
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui_components import (
    load_custom_css,
    render_header,
    render_disclaimer,
    render_probability_chart,
    render_referral_card,
)
from src.prediction_service import (
    predict_lesion,
    validate_uploaded_file,
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
)

st.set_page_config(
    page_title="Skin Lesion Analysis | Dermatology Assistant",
    page_icon="🔬",
    layout="wide",
)

load_custom_css()

# Header
render_header(
    title="Skin Lesion Analysis",
    subtitle="Interactive Computer Vision Screening with Pretrained MobileNetV2",
    badge_text="Live Neural Network Inference",
)

# Mandatory Disclaimer
render_disclaimer()

# Session State Initialization
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "active_image" not in st.session_state:
    st.session_state.active_image = None
if "image_source_label" not in st.session_state:
    st.session_state.image_source_label = ""

# ------------------------------------------------------------------------------
# INPUT SECTION: UPLOAD OR SAMPLE SELECTION
# ------------------------------------------------------------------------------
col_input, col_preview = st.columns([1, 1], gap="large")

with col_input:
    st.markdown("### 📤 **1. Select or Upload Lesion Image**")
    
    # Tab selection between Upload and Built-in Samples
    tab_upload, tab_sample = st.tabs(["📁 Upload Image File", "🧪 Select Built-in Sample"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Choose a dermoscopic photo (JPG, JPEG, PNG, max 15MB):",
            type=["jpg", "jpeg", "png"],
            help="High-resolution, well-lit dermoscopic or macro photograph.",
            key="lesion_uploader",
        )

        if uploaded_file is not None:
            is_valid, err_msg, pil_img = validate_uploaded_file(uploaded_file)
            if not is_valid:
                st.error(f"❌ **Validation Error:** {err_msg}")
            else:
                st.session_state.active_image = pil_img
                st.session_state.image_source_label = f"Uploaded File: {uploaded_file.name}"

    with tab_sample:
        st.markdown(
            """
            *Don't have a lesion image handy? Select one of the pre-loaded academic samples below:*
            """
        )
        sample_dir = PROJECT_ROOT / "data" / "samples"
        sample_files = list(sample_dir.glob("*.jpg")) if sample_dir.exists() else []

        if sample_files:
            sample_options = {f.name: f for f in sample_files}
            selected_sample_name = st.selectbox(
                "Choose an academic test sample:",
                options=list(sample_options.keys()),
            )
            if st.button("Load Selected Sample Image", use_container_width=True):
                sample_path = sample_options[selected_sample_name]
                st.session_state.active_image = Image.open(sample_path)
                st.session_state.image_source_label = f"Sample: {selected_sample_name}"
                st.session_state.analysis_result = None
                st.rerun()
        else:
            st.info("No pre-packaged samples found in data/samples.")

    # Image Controls
    if st.session_state.active_image is not None:
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            analyze_clicked = st.button("🔬 **Analyze Lesion**", type="primary", use_container_width=True)
        with btn_col2:
            if st.button("🗑️ Clear Image", use_container_width=True):
                st.session_state.active_image = None
                st.session_state.analysis_result = None
                st.session_state.image_source_label = ""
                st.rerun()

with col_preview:
    st.markdown("### 🖼️ **Image Preview & QA Verification**")
    if st.session_state.active_image is not None:
        img = st.session_state.active_image
        w, h = img.size
        st.image(img, caption=st.session_state.image_source_label, use_container_width=True)
        
        # Image Metadata Card
        st.markdown(
            f"""
            <div style="background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.75rem 1rem; font-size: 0.85rem; color: #475569;">
                <strong>Dimensions:</strong> {w} × {h} pixels &nbsp;|&nbsp; 
                <strong>Color Channels:</strong> {img.mode} &nbsp;|&nbsp; 
                <strong>Status:</strong> Ready for MobileNetV2 Normalization (224×224)
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("👈 Please upload an image or select a sample from the left panel to preview.")

st.markdown("---")

# ------------------------------------------------------------------------------
# INFERENCE EXECUTION
# ------------------------------------------------------------------------------
if st.session_state.active_image is not None and 'analyze_clicked' in locals() and analyze_clicked:
    with st.spinner("Executing MobileNetV2 inference, normalizing tensors, and computing probabilities..."):
        try:
            result = predict_lesion(st.session_state.active_image)
            st.session_state.analysis_result = result
            st.toast("Inference completed successfully!", icon="✅")
        except Exception as e:
            st.error(f"❌ **Inference Error:** Failed to process image ({str(e)}).")
            st.session_state.analysis_result = None

# ------------------------------------------------------------------------------
# 2. RESULTS DASHBOARD
# ------------------------------------------------------------------------------
if st.session_state.analysis_result is not None:
    res = st.session_state.analysis_result

    st.markdown("## 📊 **Results Dashboard**")
    
    # 1. Prominent Referral Card
    render_referral_card(res)

    # 2. Probability Breakdown & Detailed Table
    col_chart, col_details = st.columns([1.1, 0.9], gap="large")

    with col_chart:
        st.markdown("#### 📈 **Class Probability Distribution**")
        render_probability_chart(res["ordered_breakdown"])

    with col_details:
        st.markdown("#### 📋 **Diagnostic Scoring Breakdown**")
        
        # Build clean dataframe
        df_display = pd.DataFrame([
            {
                "Code": item["code"],
                "Lesion Category": item["medical_name"],
                "Confidence": f"{item['percentage']:.2f}%",
                "Referral Tier": item["risk_tier"],
            }
            for item in res["ordered_breakdown"]
        ])
        
        st.dataframe(
            df_display,
            use_container_width=True,
            hide_index=True,
        )

    # 3. Clinical Category Context
    with st.expander(f"📖 Clinical Details for Predicted Category: {res['predicted_name']}", expanded=True):
        st.markdown(f"**Medical Nomenclature:** `{res['predicted_label']}` — {res['predicted_name']}")
        st.markdown(f"**Biological Description:** {res['description']}")
        st.markdown(
            f"""
            **Referral Protocol:**  
            {res['referral']['action']}
            """
        )
        st.caption(
            "Note: Automated classifications are statistical approximations based on the HAM10000 training distribution. "
            "They do not replace formal histopathologic biopsy or clinical dermoscopy."
        )

    # 4. Low Confidence Alert if applicable
    if res["is_uncertain"]:
        st.warning(
            "⚠️ **Uncertain Prediction Warning:** The model's top softmax probability is below the confidence threshold "
            "or closely matched by competing diagnostic classes. This uncertainty is typical of early atypical lesions or "
            "out-of-distribution imaging artifacts. Prompt professional clinical review is required."
        )

elif st.session_state.active_image is not None and st.session_state.analysis_result is None:
    st.markdown(
        """
        <div style="text-align: center; color: #64748b; padding: 2rem 0;">
            Click <strong>"🔬 Analyze Lesion"</strong> above to execute model inference and view diagnostic results.
        </div>
        """,
        unsafe_allow_html=True,
    )
