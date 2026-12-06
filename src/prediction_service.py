"""
Prediction Service for Dermatology Assistant Streamlit Application.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)

This module handles:
1. Streamlit cached model loading (load once, reuse across reruns).
2. Strict image validation (format, size, dimension, corruption).
3. MobileNetV2 tensor preprocessing and forward inference.
4. Transparent, documented clinical referral mapping complying with rubrics:
   - High-Priority Referral: MEL, BCC, AKIEC.
   - Other Categories: BKL, DF, NV, VASC.
   - Low-confidence predictions explicitly flagged as uncertain (never reassuring).
   - Never calls results a 'diagnosis'; recommends professional review for all.
"""

import io
import sys
import logging
import threading
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union
import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BEST_MODEL_CHECKPOINT,
    CLASS_MAP,
    INDEX_TO_CLASS,
    CLASS_NAMES,
    CLASS_DESCRIPTIONS,
    RISK_MAPPING,
    MELANOMA_RECALL_THRESHOLD,
    MALIGNANCY_COMBINED_THRESHOLD,
    MEDICAL_DISCLAIMER,
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
)
from src.preprocessing import validate_image_quality, preprocess_numpy

logger = logging.getLogger("prediction_service")

# High-priority referral categories mandated by rubric
HIGH_PRIORITY_CLASSES = {"mel", "bcc", "akiec"}

# Supported file extensions & decoded formats
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB limit
MIN_IMAGE_DIM = 64
MAX_IMAGE_DIM = 8192  # Guard against extreme decompression bombs on 1 GB cloud containers

# Shared thread lock protecting the cached PyTorch model across concurrent Streamlit sessions
# (prevents Grad-CAM forward/backward hooks from colliding with simultaneous torch.no_grad inference)
MODEL_INFERENCE_LOCK = threading.Lock()

# Low-confidence threshold for clinical uncertainty
LOW_CONFIDENCE_THRESHOLD = 0.35


def load_cached_model(checkpoint_path: Optional[Union[str, Path]] = None):
    """
    Cached model loader compatible with Streamlit.
    Loads MobileNetV2 weights from best_model.pth once and retains in memory.
    """
    ckpt = Path(checkpoint_path) if checkpoint_path else BEST_MODEL_CHECKPOINT
    try:
        import streamlit as st
        # Use streamlit cache_resource when available
        @st.cache_resource(show_spinner=False)
        def _get_st_model(path_str: str):
            return _load_pytorch_model(Path(path_str))
        return _get_st_model(str(ckpt))
    except Exception:
        # Fallback when running outside streamlit
        return _load_pytorch_model(ckpt)


def _load_pytorch_model(checkpoint_path: Optional[Path] = None):
    """Internal loader for PyTorch model."""
    import torch
    from src.model import build_model

    ckpt_path = checkpoint_path if checkpoint_path is not None else BEST_MODEL_CHECKPOINT

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Trained model checkpoint not found at: {ckpt_path}. "
            "Please ensure models/best_model.pth is present."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Loading MobileNetV2 checkpoint from {ckpt_path} on {device}...")

    model = build_model(pretrained=False, freeze_backbone=False)
    try:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(ckpt_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    logger.info("Model loaded and placed in evaluation mode.")
    return model, device


def validate_uploaded_file(uploaded_file) -> Tuple[bool, Optional[str], Optional[Image.Image]]:
    """
    Validate uploaded image file stream against security, size, format, and dimension constraints.
    Returns:
        (is_valid, error_message, pil_image)
    """
    if uploaded_file is None:
        return False, "No file uploaded. Please select an image.", None

    # Check file name extension
    file_name = getattr(uploaded_file, "name", "").lower()
    suffix = Path(file_name).suffix
    if suffix not in ALLOWED_EXTENSIONS:
        return (
            False,
            f"Unsupported file format '{suffix}'. Please upload a JPG, JPEG, or PNG image.",
            None,
        )

    # Check file size limit
    file_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    if len(file_bytes) == 0:
        return False, "The uploaded file is empty (0 bytes).", None

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        return (
            False,
            f"File size ({size_mb:.1f} MB) exceeds maximum allowed limit of 15 MB.",
            None,
        )

    # Validate image bytes decoding & real container format
    try:
        pil_img = Image.open(io.BytesIO(file_bytes))
        decoded_format = (pil_img.format or "").upper()
        if decoded_format not in ALLOWED_PIL_FORMATS:
            return (
                False,
                f"Unsupported decoded image format '{decoded_format or 'unknown'}'. Please upload a valid JPG or PNG image.",
                None,
            )
        w, h = pil_img.size
        if w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM:
            return (
                False,
                f"Image dimensions ({w}x{h}) exceed the maximum supported resolution of {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM} pixels.",
                None,
            )
        pil_img.load()  # Force decode to detect truncated/corrupted payloads
        pil_img = ImageOps.exif_transpose(pil_img)
    except Exception as e:
        return False, f"Image decoding failed: File appears to be corrupted or invalid ({str(e)}).", None

    # Check minimum dimensions (post-EXIF transpose)
    w, h = pil_img.size
    if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
        return (
            False,
            f"Image dimensions ({w}x{h}) are too small for diagnostic analysis. Minimum size is {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM} pixels.",
            None,
        )

    # Normalize alpha/palette modes with white background compositing before quality check
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        pil_img = bg

    # Convert to standard 3-channel RGB and verify pixel variance (reject blank/solid images immediately on upload)
    is_quality_valid, quality_err, pil_img = validate_image_quality(
        pil_img,
        min_resolution=(MIN_IMAGE_DIM, MIN_IMAGE_DIM),
    )
    if not is_quality_valid:
        return False, quality_err, None

    return True, None, pil_img


def predict_lesion(
    image_input: Union[Image.Image, Any],
    checkpoint_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Execute full inference pipeline using the actual trained MobileNetV2 model.
    
    Args:
        image_input: PIL Image instance or Streamlit UploadedFile
        checkpoint_path: Optional custom path to model weights checkpoint
        
    Returns:
        Rich dictionary with predicted class, probabilities, referral triage, and explanations.
    """
    import torch

    # Step 1: Validate input
    if isinstance(image_input, Image.Image):
        pil_img = ImageOps.exif_transpose(image_input)
        if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
            rgba = pil_img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            pil_img = bg
        elif pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
    else:
        valid, err, pil_img = validate_uploaded_file(image_input)
        if not valid:
            raise ValueError(err)

    # Step 2: Load model from cache
    model, device = load_cached_model(checkpoint_path=checkpoint_path)

    # Step 3: Preprocess image identically to training pipeline
    chw_numpy = preprocess_numpy(pil_img)
    input_tensor = torch.from_numpy(chw_numpy).unsqueeze(0).to(device)

    # Step 4: Model Inference (thread-safe against concurrent Grad-CAM sessions)
    with MODEL_INFERENCE_LOCK:
        with torch.no_grad():
            logits = model(input_tensor)
            probs_tensor = torch.softmax(logits, dim=1)

    logits_arr = logits.squeeze(0).cpu().numpy()
    probs_arr = probs_tensor.squeeze(0).cpu().numpy()

    # Step 5: Format 7 class probabilities
    ordered_classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    class_probs = {c: float(probs_arr[CLASS_MAP[c]]) for c in ordered_classes}

    top_idx = int(np.argmax(probs_arr))
    top_code = INDEX_TO_CLASS[top_idx]
    top_conf = float(probs_arr[top_idx])
    top_conf_pct = round(top_conf * 100, 2)

    # Check for low-confidence / uncertain predictions (explicit native Python bool for JSON safety)
    sorted_probs = sorted((float(p) for p in probs_arr), reverse=True)
    margin = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else 1.0
    is_uncertain = bool((top_conf < LOW_CONFIDENCE_THRESHOLD) or (margin < 0.05))

    # Step 6: Transparent Documented Referral Stratification
    # High-priority categories: MEL, BCC, AKIEC + clinical safety recall thresholds
    p_mel = float(class_probs["mel"])
    total_high_priority_prob = float(class_probs["mel"] + class_probs["bcc"] + class_probs["akiec"])
    mel_override = bool((p_mel >= MELANOMA_RECALL_THRESHOLD) and (top_code != "mel"))
    combined_override = bool(
        (total_high_priority_prob >= MALIGNANCY_COMBINED_THRESHOLD)
        and (top_code not in HIGH_PRIORITY_CLASSES)
        and not mel_override
    )
    is_high_priority = bool((top_code in HIGH_PRIORITY_CLASSES) or mel_override or combined_override)

    if mel_override:
        referral_tier = "High-Priority Referral (Melanoma Safety Override)"
        referral_severity = "danger"
        referral_flag = "🚨 HIGH-PRIORITY REFERRAL — MELANOMA CUE ABOVE 30%"
        referral_badge = "badge-high"
        referral_action = (
            f"Safety Recall Override: Although the top category was {CLASS_NAMES[top_code]} ({top_conf_pct:.1f}%), "
            f"Melanoma confidence reached {p_mel*100:.1f}% (≥ {MELANOMA_RECALL_THRESHOLD*100:.0f}% screening cue). "
            "Prompt face-to-face dermatologist examination and dermoscopy are strongly recommended."
        )
    elif combined_override:
        referral_tier = "High-Priority Referral (Combined Risk Threshold)"
        referral_severity = "danger"
        referral_flag = "⚠️ SPECIALIST ASSESSMENT — COMBINED HIGH-PRIORITY CUE ≥ 40%"
        referral_badge = "badge-high"
        referral_action = (
            f"Combined High-Priority Cue: Although the top category was {CLASS_NAMES[top_code]} ({top_conf_pct:.1f}%), "
            f"the summed MEL + BCC + AKIEC probability reached {total_high_priority_prob*100:.1f}% "
            f"(≥ {MALIGNANCY_COMBINED_THRESHOLD*100:.0f}% triage threshold). Specialist dermatological evaluation is advised."
        )
    elif top_code in HIGH_PRIORITY_CLASSES:
        referral_tier = "High-Priority Referral"
        referral_severity = "danger"
        referral_flag = "🚨 HIGH-PRIORITY REFERRAL RECOMMENDED"
        referral_badge = "badge-high"
        if top_code == "mel":
            referral_action = (
                "Predicted Melanoma. Highly aggressive malignant neoplasm. "
                "Urgent face-to-face consultation with a board-certified dermatologist "
                "for dermoscopic evaluation and prompt excisional biopsy is urgently recommended."
            )
        elif top_code == "bcc":
            referral_action = (
                "Predicted Basal Cell Carcinoma. Malignant neoplasm requiring timely "
                "dermatological or surgical evaluation for histologic staging and complete surgical excision."
            )
        else:  # akiec
            referral_action = (
                "Predicted Actinic Keratosis / Intraepithelial Carcinoma. Pre-malignant lesion. "
                "Specialist dermatological consultation recommended for evaluation and treatment (cryotherapy/topical)."
            )
        if is_uncertain:
            referral_action += (
                " Note: Model confidence is moderate or closely contested across classes; "
                "high-priority specialist dermoscopy remains strongly recommended."
            )
    elif is_uncertain:
        referral_tier = "Uncertain / Inconclusive"
        referral_severity = "warning"
        referral_flag = "⚠️ INCONCLUSIVE – LOW MODEL CONFIDENCE"
        referral_badge = "badge-uncertain"
        referral_action = (
            "The model confidence is low or ambiguous across multiple categories. "
            "This result is UNCERTAIN and must NOT be considered reassuring. "
            "A comprehensive in-person dermatological examination with dermoscopy is strongly advised."
        )
    else:
        # BKL, DF, NV, VASC
        referral_tier = "Routine Dermatological Review"
        referral_severity = "success"
        referral_flag = "📋 ROUTINE CLINICAL REVIEW RECOMMENDED"
        referral_badge = "badge-routine"
        referral_action = (
            f"Predicted {CLASS_NAMES[top_code]} (typically benign category). "
            "Continue standard ABCDE self-monitoring. As with all automated screening outputs, "
            "routine clinical correlation by a medical professional is recommended. "
            "Seek immediate medical attention if the lesion changes in size, shape, color, or begins bleeding."
        )

    # Build ordered breakdown list for Plotly chart and tables
    breakdown = []
    for c in ordered_classes:
        p = class_probs[c]
        breakdown.append({
            "code": c.upper(),
            "medical_name": CLASS_NAMES[c],
            "probability": p,
            "percentage": round(p * 100, 2),
            "is_high_priority": c in HIGH_PRIORITY_CLASSES,
            "risk_tier": "High Priority" if c in HIGH_PRIORITY_CLASSES else "Routine / Other",
            "description": CLASS_DESCRIPTIONS[c],
        })

    # Sort breakdown descending for display
    breakdown.sort(key=lambda x: x["probability"], reverse=True)

    return {
        "predicted_code": top_code,
        "predicted_label": top_code.upper(),
        "predicted_name": CLASS_NAMES[top_code],
        "confidence": top_conf,
        "confidence_percentage": top_conf_pct,
        "is_uncertain": is_uncertain,
        "is_high_priority": is_high_priority,
        "mel_override": mel_override,
        "combined_override": combined_override,
        "description": CLASS_DESCRIPTIONS[top_code],
        "referral": {
            "tier": referral_tier,
            "flag": referral_flag,
            "severity": referral_severity,
            "badge_class": referral_badge,
            "action": referral_action,
        },
        "all_probabilities": class_probs,
        "ordered_breakdown": breakdown,
        "raw_logits": {c: float(logits_arr[CLASS_MAP[c]]) for c in ordered_classes},
        "disclaimer": MEDICAL_DISCLAIMER,
    }
