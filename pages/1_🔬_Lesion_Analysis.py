"""
Skin Lesion Analysis & Real-Time Model Inference Dashboard.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import json
import sys
import time
from datetime import datetime, timezone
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
    render_top_navbar,
    render_sidebar,
    render_header,
    render_section_heading,
    render_disclaimer,
    render_confidence_gauge,
    render_animated_score_bars,
    render_probability_chart,
    render_referral_card,
    render_scanning_loader,
    render_error_animation,
    render_success_animation,
    render_footer,
    generate_gradcam_overlay,
)
from src.prediction_service import (
    predict_lesion,
    validate_uploaded_file,
)

st.set_page_config(
    page_title="Skin Lesion Analysis | DermAssist AI",
    page_icon="🔬",
    layout="wide",
)

load_custom_css()
render_sidebar()
render_top_navbar(active_page="analysis")

render_header(
    title="Skin Lesion Analysis",
    subtitle="Upload a dermoscopic photo or pick a held-out HAM10000 sample for live MobileNetV2 inference & Grad-CAM.",
    badge_text="Live PyTorch Inference",
)
render_disclaimer()

# Session State Initialization
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "active_image" not in st.session_state:
    st.session_state.active_image = None
if "image_source_label" not in st.session_state:
    st.session_state.image_source_label = ""
if "uploader_nonce" not in st.session_state:
    st.session_state.uploader_nonce = 0
if "last_uploaded_file_id" not in st.session_state:
    st.session_state.last_uploaded_file_id = None
if "gradcam_cache_key" not in st.session_state:
    st.session_state.gradcam_cache_key = None
if "gradcam_image" not in st.session_state:
    st.session_state.gradcam_image = None


def format_sample_label(sample_path: Path) -> str:
    """Create human-friendly label for pre-packaged sample JPGs."""
    stem = sample_path.stem
    parts = stem.split("_")
    if len(parts) >= 4 and parts[1].lower() in CLASS_NAMES:
        dx = parts[1].lower()
        isic_id = "_".join(parts[2:])
        return f"{dx.upper()} — {CLASS_NAMES[dx]} ({isic_id})"
    return f"Academic Synthetic Sample ({stem})"


# ------------------------------------------------------------------------------
# 1. INTERACTIVE UPLOAD & IMAGE PREVIEW WORKSPACE
# ------------------------------------------------------------------------------
col_input, col_preview = st.columns([1.08, 0.92], gap="large")

with col_input:
    render_section_heading("1. Lesion Image Acquisition", "upload")

    tab_upload, tab_sample = st.tabs(["Upload Photo (JPG / PNG)", "Real HAM10000 Test Samples"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Drag & drop a dermoscopic skin image or click Browse files",
            type=["jpg", "jpeg", "png"],
            help="Supported: JPG, JPEG, PNG • Min 64×64 px • Max 15 MB.",
            key=f"lesion_uploader_{st.session_state.uploader_nonce}",
        )

        st.markdown(
            '<div style="display:flex; flex-wrap:wrap; gap:0.45rem; margin: 0.35rem 0 0.75rem 0;">'
            '<span class="badge-tag badge-routine">JPG / JPEG / PNG</span>'
            '<span class="badge-tag badge-routine">Min 64×64 px</span>'
            '<span class="badge-tag badge-routine">Max 15 MB</span>'
            '<span class="badge-tag badge-uncertain">RGB / Grayscale / RGBA</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        if uploaded_file is not None:
            file_uid = getattr(uploaded_file, "file_id", uploaded_file.name)
            if file_uid != st.session_state.last_uploaded_file_id:
                is_valid, err_msg, pil_img = validate_uploaded_file(uploaded_file)
                if not is_valid:
                    render_error_animation("Image Validation Failed", err_msg)
                    st.session_state.active_image = None
                    st.session_state.analysis_result = None
                    st.session_state.gradcam_cache_key = None
                    st.session_state.gradcam_image = None
                    st.session_state.image_source_label = ""
                else:
                    st.session_state.active_image = pil_img
                    st.session_state.image_source_label = f"Uploaded File: {uploaded_file.name}"
                    st.session_state.analysis_result = None
                    st.session_state.gradcam_cache_key = None
                    st.session_state.gradcam_image = None
                    st.session_state.last_uploaded_file_id = file_uid
                    render_success_animation(
                        "Image Validated Successfully",
                        f"{uploaded_file.name} passed format, EXIF orientation, resolution, and pixel variance checks.",
                        variant="success",
                    )

    with tab_sample:
        st.caption("Select a held-out HAM10000 test image (one per diagnostic class) to run genuine MobileNetV2 inference:")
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
            if st.button("Load Sample Into Preview", use_container_width=True, type="secondary"):
                sample_path = sample_options[selected_label]
                st.session_state.active_image = Image.open(sample_path).copy()
                st.session_state.image_source_label = selected_label
                st.session_state.analysis_result = None
                st.session_state.gradcam_cache_key = None
                st.session_state.gradcam_image = None
                st.session_state.uploader_nonce += 1
                st.session_state.last_uploaded_file_id = None
                st.rerun()
        else:
            st.info("No pre-packaged samples found in `data/samples/`.")

    if st.session_state.active_image is not None:
        st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
        btn_col1, btn_col2 = st.columns([1.45, 1.0])
        with btn_col1:
            analyze_clicked = st.button("Analyze lesion", type="primary", use_container_width=True)
        with btn_col2:
            if st.button("Clear", type="secondary", use_container_width=True):
                st.session_state.active_image = None
                st.session_state.analysis_result = None
                st.session_state.gradcam_cache_key = None
                st.session_state.gradcam_image = None
                st.session_state.image_source_label = ""
                st.session_state.uploader_nonce += 1
                st.session_state.last_uploaded_file_id = None
                st.rerun()

with col_preview:
    render_section_heading("2. Image Preview & Quality Verification", "eye")
    if st.session_state.active_image is not None:
        img = st.session_state.active_image
        w, h = img.size
        st.image(img, caption=st.session_state.image_source_label, use_container_width=True)
        st.markdown(
            f'<div class="img-meta-bar">'
            f'<span><strong>Dimensions:</strong> <code>{w} × {h} px</code></span>'
            f'<span><strong>Color Mode:</strong> <code>{img.mode}</code></span>'
            f'<span style="color: #059669; font-weight: 600;">✓ Validated for 224×224 Inference</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="clinical-card" style="text-align: center; padding: 3.6rem 1.5rem; border: 1.5px dashed #cbd5e1; background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);">'
            '<div style="display:inline-flex; align-items:center; justify-content:center; width:52px; height:52px; border-radius:14px; background:rgba(13,148,136,0.1); color:#0d9488; margin-bottom:0.8rem;">'
            '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>'
            '</div>'
            '<h4 style="margin: 0 0 0.4rem 0;">Ready for Lesion Upload</h4>'
            '<p style="font-size: 0.9rem; color: #64748b; margin: 0;">'
            'Upload a JPG/PNG dermoscopic image or pick a real HAM10000 sample from the left panel to preview and analyze.'
            '</p>'
            '</div>',
            unsafe_allow_html=True,
        )

st.markdown("---")

# ------------------------------------------------------------------------------
# 2. INFERENCE EXECUTION WITH ANIMATED OPTICAL LASER-SCAN LOADER
# ------------------------------------------------------------------------------
if st.session_state.active_image is not None and "analyze_clicked" in locals() and analyze_clicked:
    scan_slot = st.empty()
    try:
        scan_slot.markdown(
            render_scanning_loader("Verifying RGB color channels & EXIF orientation...", 28, active_step=0),
            unsafe_allow_html=True,
        )
        time.sleep(0.18)
        scan_slot.markdown(
            render_scanning_loader("Scaling dermoscopic tensor to 224×224 & applying ImageNet normalization...", 56, active_step=1),
            unsafe_allow_html=True,
        )
        time.sleep(0.18)
        scan_slot.markdown(
            render_scanning_loader("Executing deterministic MobileNetV2 forward pass & safety triage...", 84, active_step=2),
            unsafe_allow_html=True,
        )
        result = predict_lesion(st.session_state.active_image)
        scan_slot.markdown(
            render_scanning_loader("7-class confidence scores & safety stratification ready!", 100, active_step=3),
            unsafe_allow_html=True,
        )
        time.sleep(0.16)
        scan_slot.empty()
        st.session_state.analysis_result = result
        st.toast("Model analysis completed!", icon="✅")
    except Exception as e:
        scan_slot.empty()
        render_error_animation("Inference Pipeline Error", f"Failed to process image ({str(e)}).")
        st.session_state.analysis_result = None

# ------------------------------------------------------------------------------
# 3. MEDICALLY RESPONSIBLE PREDICTION RESULTS DASHBOARD
# ------------------------------------------------------------------------------
if st.session_state.analysis_result is not None:
    res = st.session_state.analysis_result
    probs = res["all_probabilities"]
    p_mel = probs.get("mel", 0.0) * 100
    p_high_total = (probs.get("mel", 0.0) + probs.get("bcc", 0.0) + probs.get("akiec", 0.0)) * 100

    render_section_heading("Prediction Results & Assessment Guidance", "activity")

    if res["is_high_priority"]:
        render_success_animation(
            f"Analysis Complete — High-Priority Specialist Cue ({res['predicted_label']} • {res['confidence_percentage']:.1f}%)",
            res["referral"]["tier"] + " triggered. Prompt in-person dermatological evaluation is strongly advised.",
            variant="high_alert",
        )
    elif res["is_uncertain"]:
        render_success_animation(
            f"Analysis Complete — Inconclusive Margin ({res['predicted_label']} • {res['confidence_percentage']:.1f}%)",
            "Model confidence is low or closely contested across classes; professional dermoscopy is advised.",
            variant="warning",
        )
    else:
        render_success_animation(
            f"Analysis Complete — Routine Review Category ({res['predicted_label']} • {res['confidence_percentage']:.1f}%)",
            f"Predicted {res['predicted_name']} with standard clinical follow-up guidance.",
            variant="success",
        )

    # Asymmetric Result Overview Row: SVG Confidence Gauge + KPI Summary Cards
    res_left, res_right = st.columns([0.36, 0.64], gap="large")
    with res_left:
        render_confidence_gauge(
            confidence_pct=res["confidence_percentage"],
            predicted_label=res["predicted_label"],
            is_uncertain=res["is_uncertain"],
            is_high_priority=res["is_high_priority"],
        )
    with res_right:
        k1, k2 = st.columns(2)
        with k1:
            st.markdown(
                '<div class="metric-box">'
                f'<div class="metric-value">{res["predicted_label"]}</div>'
                '<div class="metric-label">Primary Predicted Category</div>'
                f'<div class="metric-sub">{res["predicted_name"]}</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        with k2:
            mel_cue = "Above 30% MEL Cue" if p_mel >= (MELANOMA_RECALL_THRESHOLD * 100) else "Below 30% MEL Cue"
            border_c = "#dc2626" if p_high_total >= 40 else "#0284c7"
            st.markdown(
                f'<div class="metric-box" style="border-top-color: {border_c};">'
                f'<div class="metric-value">{p_high_total:.1f}%</div>'
                '<div class="metric-label">High-Priority Category Sum</div>'
                f'<div class="metric-sub">MEL: {p_mel:.1f}% ({mel_cue})</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        render_referral_card(res)

    if res["is_uncertain"]:
        st.warning(
            "Uncertain Model Output: The top softmax score is low or closely contested by competing categories. "
            "Uncertain predictions must never be interpreted as reassuring—professional dermatological assessment is advised."
        )

    # Interactive Results Tabs
    tab_bars, tab_gradcam, tab_context = st.tabs([
        "7-Class Confidence Scores",
        "Visual Attention (Grad-CAM)",
        "Category Explanation & Next Steps",
    ])

    with tab_bars:
        col_left, col_right = st.columns([1.05, 0.95], gap="large")
        with col_left:
            render_animated_score_bars(res["ordered_breakdown"])
        with col_right:
            render_probability_chart(res["ordered_breakdown"])

        with st.expander("View Tabular Breakdown of All 7 Model Confidence Scores", expanded=False):
            df_display = pd.DataFrame([
                {
                    "Code": item["code"],
                    "Diagnostic Category": item["medical_name"],
                    "Model Confidence": f"{item['percentage']:.2f}%",
                    "Documented Tier": "Specialist Assessment" if item["is_high_priority"] else "Standard Follow-Up",
                }
                for item in res["ordered_breakdown"]
            ])
            st.dataframe(df_display, use_container_width=True, hide_index=True)

    with tab_gradcam:
        st.markdown("#### **MobileNetV2 Spatial Attention (Grad-CAM Saliency)**")
        st.caption(
            f"Visualizing gradients in the final convolutional block (`backbone.features[-1]`) for `{res['predicted_label']}`. "
            "Warmer red/yellow highlights indicate image regions that contributed most strongly to the model output."
        )
        cache_key = (st.session_state.image_source_label, res["predicted_code"], res["confidence_percentage"])
        if st.session_state.gradcam_cache_key != cache_key:
            st.session_state.gradcam_image = generate_gradcam_overlay(st.session_state.active_image, res["predicted_code"])
            st.session_state.gradcam_cache_key = cache_key
        gradcam_img = st.session_state.gradcam_image
        if gradcam_img is not None:
            g1, g2 = st.columns(2, gap="large")
            with g1:
                st.image(st.session_state.active_image, caption="Original Input Photograph", use_container_width=True)
            with g2:
                st.image(gradcam_img, caption=f"Grad-CAM Overlay ({res['predicted_label']})", use_container_width=True)
        else:
            st.info("Grad-CAM saliency overlay could not be computed for this input.")

    with tab_context:
        c_left, c_right = st.columns([1.05, 0.95], gap="large")
        with c_left:
            st.markdown(
                f'<div class="clinical-card">'
                f'<div class="specimen-top"><span class="specimen-code" style="background:rgba(13,148,136,0.14); color:#0d9488;">{res["predicted_label"]}</span>'
                f'<span class="specimen-auc">{res["confidence_percentage"]:.1f}% confidence</span></div>'
                f'<h4 style="margin:0.2rem 0 0.45rem 0;">{res["predicted_name"]}</h4>'
                f'<p class="step-card-desc" style="font-size:0.86rem; margin-bottom:0.65rem;">{res["description"]}</p>'
                f'<div class="kv-item" style="margin-top:0.55rem;">'
                f'<div class="kv-k">Recommended Next Step</div>'
                f'<div style="font-size:0.84rem; font-weight:600; margin-top:0.15rem;">{res["referral"]["action"]}</div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            export_payload = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "image_source": st.session_state.image_source_label,
                "predicted_code": res["predicted_code"],
                "predicted_name": res["predicted_name"],
                "confidence_percentage": res["confidence_percentage"],
                "is_high_priority": res["is_high_priority"],
                "is_uncertain": res["is_uncertain"],
                "mel_override": res["mel_override"],
                "combined_override": res["combined_override"],
                "referral_tier": res["referral"]["tier"],
                "referral_action": res["referral"]["action"],
                "all_probabilities": {k: round(v, 6) for k, v in res["all_probabilities"].items()},
                "disclaimer": res["disclaimer"],
            }
            st.download_button(
                label="Download screening summary (JSON)",
                data=json.dumps(export_payload, indent=2),
                file_name=f"dermassist_summary_{res['predicted_code']}.json",
                mime="application/json",
                use_container_width=True,
            )
        with c_right:
            abcde_items = [
                ("A", "Asymmetry", "One half does not match the other."),
                ("B", "Border", "Irregular, scalloped, or blurred edges."),
                ("C", "Color", "Multiple shades of brown, black, red, or blue."),
                ("D", "Diameter", "Larger than 6 mm or expanding."),
                ("E", "Evolution", "Any change in size, shape, color, or bleeding."),
            ]
            tiles_html = "".join(
                f'<div class="abcde-tile">'
                f'<span class="abcde-letter">{ltr}</span>'
                f'<div><div class="step-card-title" style="font-size:0.88rem; margin-bottom:0.1rem;">{title}</div>'
                f'<div class="step-card-desc" style="font-size:0.79rem;">{desc}</div></div>'
                f'</div>'
                for ltr, title, desc in abcde_items
            )
            st.markdown(tiles_html, unsafe_allow_html=True)

elif st.session_state.active_image is not None and st.session_state.analysis_result is None:
    st.markdown(
        '<div class="spec-tile-sub" style="text-align: center; padding: 1.35rem 0; font-size: 0.94rem;">'
        'Image validated. Click <strong>"Analyze lesion"</strong> above to run MobileNetV2 inference.'
        '</div>',
        unsafe_allow_html=True,
    )

render_footer()
