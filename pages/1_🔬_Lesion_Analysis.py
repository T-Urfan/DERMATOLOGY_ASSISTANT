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

from src.config import CLASS_NAMES, MELANOMA_RECALL_THRESHOLD
from src.ui_components import (
    load_custom_css,
    render_sidebar,
    render_header,
    render_disclaimer,
    render_probability_chart,
    render_referral_card,
    render_footer,
    generate_gradcam_overlay,
)
from src.prediction_service import (
    predict_lesion,
    validate_uploaded_file,
)

st.set_page_config(
    page_title="Skin Lesion Analysis | Dermatology Assistant",
    page_icon="🔬",
    layout="wide",
)

load_custom_css()
render_sidebar()

render_header(
    title="Skin Lesion Analysis",
    subtitle="Upload a dermoscopic photo or pick a real HAM10000 test image for live MobileNetV2 inference & Grad-CAM explainability",
    badge_text="Live Neural Network Inference",
)
render_disclaimer()

# Session State Initialization
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "active_image" not in st.session_state:
    st.session_state.active_image = None
if "image_source_label" not in st.session_state:
    st.session_state.image_source_label = ""


def format_sample_label(sample_path: Path) -> str:
    """Create human-friendly label for pre-packaged sample JPGs."""
    stem = sample_path.stem
    parts = stem.split("_")
    # Matches sample_<dx>_ISIC_<id>
    if len(parts) >= 4 and parts[1].lower() in CLASS_NAMES:
        dx = parts[1].lower()
        isic_id = "_".join(parts[2:])
        return f"🧬 {dx.upper()} — {CLASS_NAMES[dx]} ({isic_id})"
    return f"🧪 Academic Synthetic Sample ({stem})"


# ------------------------------------------------------------------------------
# INPUT SECTION: UPLOAD OR BUILT-IN HAM10000 SAMPLES
# ------------------------------------------------------------------------------
col_input, col_preview = st.columns([1.05, 0.95], gap="large")

with col_input:
    st.markdown("### 📤 **1. Select or Upload Lesion Image**")

    tab_upload, tab_sample = st.tabs(["📁 Upload Photo (JPG / PNG)", "🧪 Real HAM10000 Samples"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Drag and drop a dermoscopic image (JPG, JPEG, PNG — max 15 MB):",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG, PNG. Minimum size: 64×64 px.",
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
        st.caption("Select a held-out HAM10000 test image (one from each of the 7 lesion categories) to evaluate live inference:")
        sample_dir = PROJECT_ROOT / "data" / "samples"
        real_samples = sorted(sample_dir.glob("sample_*_ISIC_*.jpg")) if sample_dir.exists() else []
        other_samples = sorted([p for p in sample_dir.glob("*.jpg") if p not in real_samples]) if sample_dir.exists() else []
        sample_files = real_samples + other_samples

        if sample_files:
            sample_options = {format_sample_label(f): f for f in sample_files}
            selected_label = st.selectbox(
                "Choose a verified lesion sample:",
                options=list(sample_options.keys()),
            )
            if st.button("📥 Load Sample Into Preview", use_container_width=True, type="secondary"):
                sample_path = sample_options[selected_label]
                st.session_state.active_image = Image.open(sample_path).copy()
                st.session_state.image_source_label = selected_label
                st.session_state.analysis_result = None
                st.rerun()
        else:
            st.info("No pre-packaged samples found in `data/samples/`.")

    if st.session_state.active_image is not None:
        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        btn_col1, btn_col2 = st.columns([1.4, 1.0])
        with btn_col1:
            analyze_clicked = st.button("🔬 Analyze Lesion Now", type="primary", use_container_width=True)
        with btn_col2:
            if st.button("🗑️ Clear Image", type="secondary", use_container_width=True):
                st.session_state.active_image = None
                st.session_state.analysis_result = None
                st.session_state.image_source_label = ""
                st.rerun()

with col_preview:
    st.markdown("### 🖼️ **2. Image Preview & QA Check**")
    if st.session_state.active_image is not None:
        img = st.session_state.active_image
        w, h = img.size
        st.image(img, caption=st.session_state.image_source_label, use_container_width=True)
        st.markdown(
            f"""
            <div class="img-meta-bar">
                <span><strong>Resolution:</strong> {w} × {h} px</span>
                <span><strong>Mode:</strong> {img.mode}</span>
                <span style="color: #059669; font-weight: 600;">✓ Validated for 224×224 Inference</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="clinical-card" style="text-align: center; padding: 3.5rem 1.5rem; border-style: dashed; background-color: #fafcff;">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🩺</div>
                <h4 style="color: #0f2942; margin: 0 0 0.4rem 0;">No Lesion Image Selected</h4>
                <p style="font-size: 0.9rem; color: #64748b; margin: 0;">
                    Upload a JPG/PNG image or pick a real HAM10000 sample on the left panel to begin screening.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("---")

# ------------------------------------------------------------------------------
# INFERENCE EXECUTION
# ------------------------------------------------------------------------------
if st.session_state.active_image is not None and "analyze_clicked" in locals() and analyze_clicked:
    with st.spinner("Running MobileNetV2 inference & computing Grad-CAM visual attention..."):
        try:
            result = predict_lesion(st.session_state.active_image)
            st.session_state.analysis_result = result
            st.toast("Lesion screening completed!", icon="✅")
        except Exception as e:
            st.error(f"❌ **Inference Error:** Failed to process image ({str(e)}).")
            st.session_state.analysis_result = None

# ------------------------------------------------------------------------------
# 3. RESULTS DASHBOARD
# ------------------------------------------------------------------------------
if st.session_state.analysis_result is not None:
    res = st.session_state.analysis_result
    probs = res["all_probabilities"]
    p_mel = probs.get("mel", 0.0) * 100
    p_high_total = (probs.get("mel", 0.0) + probs.get("bcc", 0.0) + probs.get("akiec", 0.0)) * 100

    st.markdown("## 📊 **Screening Results Dashboard**")

    # Top 3 KPI Summary Cards
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value">{res['predicted_label']}</div>
                <div class="metric-label">Top Predicted Class</div>
                <div class="metric-sub">{res['predicted_name'][:28]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        cert_label = "Uncertain (<35% / Narrow Margin)" if res["is_uncertain"] else "Distinct Top Logit"
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value">{res['confidence_percentage']:.1f}%</div>
                <div class="metric-label">Model Confidence</div>
                <div class="metric-sub">{cert_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        mel_alert = "Above 30% Triage Gate" if p_mel >= (MELANOMA_RECALL_THRESHOLD * 100) else "Below 30% Triage Gate"
        st.markdown(
            f"""
            <div class="metric-box" style="border-top-color: {'#dc2626' if p_high_total >= 40 else '#0d9488'};">
                <div class="metric-value">{p_high_total:.1f}%</div>
                <div class="metric-label">Combined High-Priority Prob.</div>
                <div class="metric-sub">MEL: {p_mel:.1f}% ({mel_alert})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # Prominent Referral Card
    render_referral_card(res)

    if res["is_uncertain"]:
        st.warning(
            "⚠️ **Uncertain Prediction Warning:** Top probability is low or closely contested by competing classes. "
            "This must NOT be interpreted as benign reassurance—in-person dermatoscopic assessment is advised."
        )

    # Interactive Result Tabs
    tab_probs, tab_gradcam, tab_context = st.tabs([
        "📊 Probability Breakdown",
        "🔍 Visual Attention (Grad-CAM)",
        "📖 Clinical Context & ABCDE Guide",
    ])

    with tab_probs:
        col_chart, col_details = st.columns([1.15, 0.85], gap="large")
        with col_chart:
            render_probability_chart(res["ordered_breakdown"])
        with col_details:
            st.markdown("#### 📋 **Detailed Class Scores**")
            df_display = pd.DataFrame([
                {
                    "Code": item["code"],
                    "Lesion Category": item["medical_name"],
                    "Probability": f"{item['percentage']:.2f}%",
                    "Referral Tier": item["risk_tier"],
                }
                for item in res["ordered_breakdown"]
            ])
            st.dataframe(df_display, use_container_width=True, hide_index=True)

    with tab_gradcam:
        st.markdown("#### 🔍 **Where Did MobileNetV2 Focus? (Grad-CAM Saliency)**")
        st.caption(
            f"Grad-CAM visualizes spatial activation gradients in the final convolutional block for `{res['predicted_label']}`. "
            "Warmer red/yellow regions contributed most strongly to the prediction."
        )
        gradcam_img = generate_gradcam_overlay(st.session_state.active_image, res["predicted_code"])
        if gradcam_img is not None:
            g1, g2 = st.columns(2, gap="large")
            with g1:
                st.image(st.session_state.active_image, caption="Original Input Image", use_container_width=True)
            with g2:
                st.image(gradcam_img, caption=f"Grad-CAM Focus Heatmap ({res['predicted_label']})", use_container_width=True)
        else:
            st.info("Grad-CAM visualization could not be generated for this image.")

    with tab_context:
        c_left, c_right = st.columns([1.1, 0.9], gap="large")
        with c_left:
            st.markdown(f"#### Medical Summary: `{res['predicted_label']}` — {res['predicted_name']}")
            st.markdown(f"**Pathology Overview:** {res['description']}")
            st.markdown(f"**Suggested Next Step:** {res['referral']['action']}")
        with c_right:
            st.markdown(
                """
                <div class="clinical-card" style="background-color: #f8fbff;">
                    <h4 style="color: #0f2942; margin-top: 0;">Standard ABCDE Lesion Checklist</h4>
                    <ul style="font-size: 0.88rem; color: #334155; line-height: 1.65; margin-bottom: 0;">
                        <li><strong>A — Asymmetry:</strong> One half does not match the other half.</li>
                        <li><strong>B — Border:</strong> Irregular, scalloped, or poorly defined edges.</li>
                        <li><strong>C — Color:</strong> Multiple shades (tan, brown, black, red, white, blue).</li>
                        <li><strong>D — Diameter:</strong> Greater than 6 mm (or noticeably growing).</li>
                        <li><strong>E — Evolution:</strong> Any recent change in size, shape, color, or bleeding.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

elif st.session_state.active_image is not None and st.session_state.analysis_result is None:
    st.markdown(
        """
        <div style="text-align: center; color: #475569; padding: 1.75rem 0; font-size: 0.96rem;">
            Image ready! Click <strong>"🔬 Analyze Lesion Now"</strong> above to run MobileNetV2 screening and Grad-CAM attention mapping.
        </div>
        """,
        unsafe_allow_html=True,
    )

render_footer()
