"""
Comprehensive Edge-Case, Clinical Safety Monotonicity, Perturbation Robustness,
Concurrency, and Streamlit Community Cloud Deployment Test Suite.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
"""

import io
import math
import re
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image, ImageEnhance, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BEST_MODEL_CHECKPOINT, CLASS_MAP
from src.prediction_service import (
    MAX_FILE_SIZE_BYTES,
    MAX_IMAGE_DIM,
    load_cached_model,
    predict_lesion,
    validate_uploaded_file,
)
from src.ui_components import generate_gradcam_overlay


class MockUpload:
    """Minimal Streamlit UploadedFile stand-in for testing."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def _textured_rgb(w: int, h: int, seed: int = 42) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 225, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _encode_image(img: Image.Image, fmt: str = "PNG", **save_kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def _mock_logits_from_probs(probs_by_code: dict):
    """Build logits tensor such that softmax(logits) == probs_by_code."""
    ordered = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    probs = [max(probs_by_code[c], 1e-9) for c in ordered]
    logits = torch.tensor([[math.log(p) for p in probs]], dtype=torch.float32)

    class DummyModel:
        def __call__(self, _x):
            return logits

    return DummyModel(), torch.device("cpu")


# ==============================================================================
# 1. INPUT VALIDATION, FORMAT SPOOFING, BOUNDARY & COLOR-MODE EDGE CASES
# ==============================================================================


class TestInputValidationEdgeCases:
    def test_none_file_rejected(self):
        ok, err, img = validate_uploaded_file(None)
        assert not ok and img is None and "No file" in err

    def test_zero_byte_file_rejected(self):
        ok, err, img = validate_uploaded_file(MockUpload("empty.jpg", b""))
        assert not ok and img is None and "empty" in err.lower()

    def test_exceeds_15mb_limit_rejected(self):
        oversized = b"\xff\xd8" + (b"\x00" * (MAX_FILE_SIZE_BYTES + 10))
        ok, err, img = validate_uploaded_file(MockUpload("huge.jpg", oversized))
        assert not ok and img is None and "exceeds maximum" in err.lower()

    @pytest.mark.parametrize("ext", [".bmp", ".webp", ".gif", ".tiff", ".pdf", ".txt", ".svg"])
    def test_unsupported_extensions_rejected(self, ext):
        ok, err, img = validate_uploaded_file(MockUpload(f"lesion{ext}", b"12345678"))
        assert not ok and img is None and "unsupported" in err.lower()

    @pytest.mark.parametrize(
        "payload",
        [
            b"<html><body>not an image</body></html>",
            b"%PDF-1.7\n1 0 obj\n<<>>\nendobj",
            b"Plain text masquerading as a JPEG file",
        ],
    )
    def test_deceptive_jpg_non_image_payload_rejected(self, payload):
        ok, err, img = validate_uploaded_file(MockUpload("fake.jpg", payload))
        assert not ok and img is None and "decoding failed" in err.lower()

    def test_deceptive_jpg_containing_bmp_rejected(self):
        bmp_bytes = _encode_image(_textured_rgb(128, 128), fmt="BMP")
        ok, err, img = validate_uploaded_file(MockUpload("spoofed.jpg", bmp_bytes))
        assert not ok and img is None and "unsupported decoded image format" in err.lower()

    def test_deceptive_png_containing_gif_rejected(self):
        gif_bytes = _encode_image(_textured_rgb(128, 128).convert("P"), fmt="GIF")
        ok, err, img = validate_uploaded_file(MockUpload("spoofed.png", gif_bytes))
        assert not ok and img is None and "unsupported decoded image format" in err.lower()

    def test_truncated_jpeg_rejected(self):
        full_jpg = _encode_image(_textured_rgb(256, 256), fmt="JPEG")
        truncated = full_jpg[: len(full_jpg) // 4]
        ok, err, img = validate_uploaded_file(MockUpload("broken.jpg", truncated))
        assert not ok and img is None and "decoding failed" in err.lower()

    def test_boundary_63x63_rejected(self):
        data = _encode_image(_textured_rgb(63, 63), fmt="PNG")
        ok, err, img = validate_uploaded_file(MockUpload("tiny63.png", data))
        assert not ok and img is None and "too small" in err.lower()

    def test_boundary_64x64_accepted(self):
        data = _encode_image(_textured_rgb(64, 64), fmt="PNG")
        ok, err, img = validate_uploaded_file(MockUpload("exact64.png", data))
        assert ok and err is None and img is not None and img.size == (64, 64) and img.mode == "RGB"

    def test_extreme_aspect_ratio_accepted(self):
        data = _encode_image(_textured_rgb(64, 1500), fmt="PNG")
        ok, err, img = validate_uploaded_file(MockUpload("tall.png", data))
        assert ok and err is None and img.size == (64, 1500)

    def test_high_resolution_2400x2400_accepted(self):
        data = _encode_image(_textured_rgb(2400, 2400), fmt="JPEG", quality=75)
        ok, err, img = validate_uploaded_file(MockUpload("camera_hi_res.jpg", data))
        assert ok and err is None and img.size == (2400, 2400)

    def test_excessive_dimension_guard_rejected(self):
        # Create a sparse 9000x100 PNG (tiny compressed bytes, exceeds MAX_IMAGE_DIM)
        big = Image.new("RGB", (MAX_IMAGE_DIM + 200, 100), color=(100, 120, 140))
        data = _encode_image(big, fmt="PNG")
        ok, err, img = validate_uploaded_file(MockUpload("bomb.png", data))
        assert not ok and img is None and "exceed" in err.lower()

    @pytest.mark.parametrize("color", [(0, 0, 0), (255, 255, 255), (128, 128, 128)])
    def test_uniform_blank_images_rejected(self, color):
        blank = Image.new("RGB", (224, 224), color=color)
        data = _encode_image(blank, fmt="PNG")
        ok, err, img = validate_uploaded_file(MockUpload("blank.png", data))
        assert not ok and img is None and ("uniform" in err.lower() or "blank" in err.lower())

    def test_grayscale_L_mode_accepted_and_converted(self):
        gray = _textured_rgb(160, 160).convert("L")
        data = _encode_image(gray, fmt="PNG")
        ok, err, img = validate_uploaded_file(MockUpload("gray.png", data))
        assert ok and err is None and img.mode == "RGB"

    def test_grayscale_alpha_LA_mode_white_composited(self):
        rng = np.random.default_rng(7)
        lum = rng.integers(30, 180, size=(128, 128), dtype=np.uint8)
        alpha = np.zeros((128, 128), dtype=np.uint8)
        alpha[32:96, 32:96] = 255
        la_img = Image.fromarray(np.stack([lum, alpha], axis=-1), mode="LA")
        data = _encode_image(la_img, fmt="PNG")
        ok, err, img = validate_uploaded_file(MockUpload("la.png", data))
        assert ok and err is None and img.mode == "RGB"
        assert img.getpixel((0, 0)) == (255, 255, 255)

    def test_palette_P_mode_with_transparency_white_composited(self):
        base = _textured_rgb(128, 128).convert("P", palette=Image.ADAPTIVE, colors=64)
        buf = io.BytesIO()
        base.save(buf, format="PNG", transparency=0)
        ok, err, img = validate_uploaded_file(MockUpload("palette.png", buf.getvalue()))
        assert ok and err is None and img.mode == "RGB"

    def test_cmyk_jpeg_accepted_and_converted(self):
        cmyk = _textured_rgb(180, 180).convert("CMYK")
        data = _encode_image(cmyk, fmt="JPEG")
        ok, err, img = validate_uploaded_file(MockUpload("cmyk.jpg", data))
        assert ok and err is None and img.mode == "RGB"

    def test_exif_orientation_transposed(self):
        # 240x120 image tagged with EXIF Orientation=6 (rotate 90 CW -> 120x240)
        img = _textured_rgb(240, 120)
        exif = img.getexif()
        exif[274] = 6  # Orientation tag
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif.tobytes())
        ok, err, decoded = validate_uploaded_file(MockUpload("rotated_phone.jpg", buf.getvalue()))
        assert ok and err is None and decoded.size == (120, 240)


# ==============================================================================
# 2. REAL UNSEEN HAM10000 SAMPLES & PHOTOMETRIC/GEOMETRIC PERTURBATION TESTS
# ==============================================================================


class TestRealSamplesAndPerturbations:
    def test_all_7_isic_samples_are_strictly_from_unseen_test_split(self):
        train_ids = set(pd.read_csv(PROJECT_ROOT / "data/processed/train_metadata.csv")["image_id"])
        val_ids = set(pd.read_csv(PROJECT_ROOT / "data/processed/val_metadata.csv")["image_id"])
        test_ids = set(pd.read_csv(PROJECT_ROOT / "data/processed/test_metadata.csv")["image_id"])

        real_samples = sorted((PROJECT_ROOT / "data/samples").glob("sample_*_ISIC_*.jpg"))
        assert len(real_samples) == 7
        for sp in real_samples:
            m = re.search(r"(ISIC_\d+)", sp.name)
            assert m is not None
            isic_id = m.group(1)
            assert isic_id in test_ids, f"{isic_id} not in unseen test split!"
            assert isic_id not in train_ids, f"Leakage: {isic_id} found in train split!"
            assert isic_id not in val_ids, f"Leakage: {isic_id} found in val split!"

    def test_real_malignant_samples_100_percent_high_priority_recall(self):
        malignant_samples = [
            ("sample_mel_ISIC_0026531.jpg", "mel"),
            ("sample_bcc_ISIC_0032384.jpg", "bcc"),
            ("sample_akiec_ISIC_0032173.jpg", "akiec"),
        ]
        for fname, expected_dx in malignant_samples:
            img = Image.open(PROJECT_ROOT / "data/samples" / fname)
            res = predict_lesion(img)
            assert res["predicted_code"] == expected_dx, f"{fname}: expected {expected_dx}, got {res['predicted_code']}"
            assert res["is_high_priority"] is True
            assert res["referral"]["severity"] == "danger"
            assert math.isclose(sum(res["all_probabilities"].values()), 1.0, abs_tol=1e-4)

    def test_real_benign_samples_valid_output_and_no_crash(self):
        for fname, expected_dx in [
            ("sample_nv_ISIC_0032212.jpg", "nv"),
            ("sample_vasc_ISIC_0026092.jpg", "vasc"),
        ]:
            img = Image.open(PROJECT_ROOT / "data/samples" / fname)
            res = predict_lesion(img)
            assert res["predicted_code"] == expected_dx
            assert res["referral"]["severity"] == "success"

        # All 7 real samples produce finite logits & sum(probs)==1.0
        for sp in sorted((PROJECT_ROOT / "data/samples").glob("sample_*_ISIC_*.jpg")):
            res = predict_lesion(Image.open(sp))
            assert math.isclose(sum(res["all_probabilities"].values()), 1.0, abs_tol=1e-4)
            assert all(math.isfinite(v) for v in res["raw_logits"].values())

    def test_melanoma_perturbation_robustness(self):
        """Real unseen melanoma lesion must remain High-Priority under realistic flips/rotations/brightness."""
        base_img = Image.open(PROJECT_ROOT / "data/samples/sample_mel_ISIC_0026531.jpg").convert("RGB")
        variants = {
            "hflip": base_img.transpose(Image.FLIP_LEFT_RIGHT),
            "vflip": base_img.transpose(Image.FLIP_TOP_BOTTOM),
            "rot90": base_img.rotate(90, expand=True),
            "rot180": base_img.rotate(180),
            "rot270": base_img.rotate(270, expand=True),
            "bright_up15": ImageEnhance.Brightness(base_img).enhance(1.15),
            "bright_dn15": ImageEnhance.Brightness(base_img).enhance(0.85),
            "mild_blur": base_img.filter(ImageFilter.GaussianBlur(radius=1.0)),
        }
        high_priority_hits = 0
        for name, vimg in variants.items():
            res = predict_lesion(vimg)
            assert math.isclose(sum(res["all_probabilities"].values()), 1.0, abs_tol=1e-4), name
            if res["is_high_priority"]:
                high_priority_hits += 1
        # At least 7/8 realistic camera/orientation variations must still flag High-Priority Referral
        assert high_priority_hits >= 7, f"Only {high_priority_hits}/8 melanoma perturbations flagged High-Priority"


# ==============================================================================
# 3. CLINICAL SAFETY MONOTONICITY & TRIAGE BOUNDARY TESTS
# ==============================================================================


class TestClinicalSafetyMonotonicity:
    def test_exact_melanoma_override_boundary_030(self):
        probs = {"akiec": 0.01, "bcc": 0.02, "bkl": 0.05, "df": 0.01, "mel": 0.30, "nv": 0.60, "vasc": 0.01}
        with patch("src.prediction_service.load_cached_model", return_value=_mock_logits_from_probs(probs)):
            res = predict_lesion(_textured_rgb(224, 224))
        assert res["predicted_code"] == "nv"
        assert res["mel_override"] is True
        assert res["is_high_priority"] is True
        assert res["referral"]["severity"] == "danger"

    def test_below_melanoma_override_boundary_029(self):
        probs = {"akiec": 0.01, "bcc": 0.02, "bkl": 0.05, "df": 0.01, "mel": 0.29, "nv": 0.61, "vasc": 0.01}
        with patch("src.prediction_service.load_cached_model", return_value=_mock_logits_from_probs(probs)):
            res = predict_lesion(_textured_rgb(224, 224))
        assert res["mel_override"] is False
        assert res["combined_override"] is False
        assert res["is_high_priority"] is False
        assert res["referral"]["severity"] == "success"

    def test_low_confidence_melanoma_argmax_never_downgraded_from_danger(self):
        """Monotonicity: P(mel)=0.34 as argmax (uncertain!) MUST stay danger, never amber warning."""
        probs = {"akiec": 0.02, "bcc": 0.02, "bkl": 0.29, "df": 0.01, "mel": 0.34, "nv": 0.31, "vasc": 0.01}
        with patch("src.prediction_service.load_cached_model", return_value=_mock_logits_from_probs(probs)):
            res = predict_lesion(_textured_rgb(224, 224))
        assert res["predicted_code"] == "mel"
        assert res["is_uncertain"] is True
        assert res["is_high_priority"] is True
        assert res["referral"]["severity"] == "danger"
        assert "High-Priority Referral" in res["referral"]["tier"]
        assert "moderate or closely contested" in res["referral"]["action"]

    def test_exact_combined_malignancy_override_boundary_040(self):
        probs = {"akiec": 0.10, "bcc": 0.15, "bkl": 0.05, "df": 0.02, "mel": 0.15, "nv": 0.51, "vasc": 0.02}
        with patch("src.prediction_service.load_cached_model", return_value=_mock_logits_from_probs(probs)):
            res = predict_lesion(_textured_rgb(224, 224))
        assert res["predicted_code"] == "nv"
        assert res["mel_override"] is False
        assert res["combined_override"] is True
        assert res["is_high_priority"] is True
        assert res["referral"]["severity"] == "danger"

    def test_benign_narrow_margin_flagged_uncertain_warning(self):
        probs = {"akiec": 0.02, "bcc": 0.03, "bkl": 0.40, "df": 0.05, "mel": 0.05, "nv": 0.42, "vasc": 0.03}
        with patch("src.prediction_service.load_cached_model", return_value=_mock_logits_from_probs(probs)):
            res = predict_lesion(_textured_rgb(224, 224))
        assert res["predicted_code"] == "nv"
        assert res["is_uncertain"] is True
        assert res["is_high_priority"] is False
        assert res["referral"]["severity"] == "warning"
        # Ensure full output dictionary is natively JSON-serializable (no numpy.bool_/float32)
        import json
        serialized = json.dumps(res)
        assert '"is_uncertain": true' in serialized

    def test_ood_random_gaussian_noise_no_crash(self):
        noise = _textured_rgb(256, 256, seed=999)
        res = predict_lesion(noise)
        assert res["predicted_code"] in CLASS_MAP
        assert math.isclose(sum(res["all_probabilities"].values()), 1.0, abs_tol=1e-4)
        assert all(0.0 <= p <= 1.0 for p in res["all_probabilities"].values())


# ==============================================================================
# 4. DETERMINISM, GRAD-CAM ROBUSTNESS & MULTI-THREAD CONCURRENCY
# ==============================================================================


class TestDeterminismGradCAMAndConcurrency:
    def test_deterministic_inference_five_runs(self):
        img = Image.open(PROJECT_ROOT / "data/samples/sample_mel_ISIC_0026531.jpg")
        baseline = predict_lesion(img)["all_probabilities"]
        for _ in range(4):
            cur = predict_lesion(img)["all_probabilities"]
            for k, v in baseline.items():
                assert math.isclose(cur[k], v, abs_tol=1e-6)

    def test_gradcam_all_7_classes_and_invalid_class(self):
        img = Image.open(PROJECT_ROOT / "data/samples/sample_mel_ISIC_0026531.jpg")
        for code in CLASS_MAP.keys():
            out = generate_gradcam_overlay(img, code)
            assert out is not None and isinstance(out, Image.Image)
            assert out.size == img.size and out.mode == "RGB"
        assert generate_gradcam_overlay(img, "invalid_code") is None

    def test_gradcam_rgba_and_grayscale_and_eval_mode_preserved(self):
        model, _ = load_cached_model()
        assert model.training is False
        rgba = _textured_rgb(160, 120).convert("RGBA")
        gray = _textured_rgb(160, 120).convert("L")
        out_rgba = generate_gradcam_overlay(rgba, "mel")
        out_gray = generate_gradcam_overlay(gray, "nv")
        assert out_rgba is not None and out_rgba.size == (160, 120)
        assert out_gray is not None and out_gray.size == (160, 120)
        assert model.training is False

    def test_concurrent_inference_and_gradcam_thread_safety(self):
        mel_img = Image.open(PROJECT_ROOT / "data/samples/sample_mel_ISIC_0026531.jpg").copy()
        nv_img = Image.open(PROJECT_ROOT / "data/samples/sample_nv_ISIC_0032212.jpg").copy()

        def worker(i: int):
            img = mel_img if i % 2 == 0 else nv_img
            res = predict_lesion(img)
            gcam = generate_gradcam_overlay(img, res["predicted_code"])
            return res["predicted_code"], gcam is not None and gcam.size == img.size

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(worker, range(8)))

        for i, (pred, gcam_ok) in enumerate(results):
            assert pred == ("mel" if i % 2 == 0 else "nv")
            assert gcam_ok is True


# ==============================================================================
# 5. STREAMLIT COMMUNITY CLOUD & LINUX DEPLOYMENT INTEGRITY
# ==============================================================================


class TestCloudDeploymentReadiness:
    def test_requirements_has_cpu_torch_index_and_core_libs(self):
        req = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
        assert "--extra-index-url https://download.pytorch.org/whl/cpu" in req
        for pkg in ["torch", "torchvision", "streamlit", "plotly", "pandas", "numpy", "pillow", "matplotlib"]:
            assert pkg in req.lower()

    def test_streamlit_config_toml_valid_and_cloud_safe(self):
        cfg = tomllib.loads((PROJECT_ROOT / ".streamlit/config.toml").read_text(encoding="utf-8"))
        assert cfg["server"]["headless"] is True
        assert cfg["server"]["maxUploadSize"] == 15
        # Ensure no conflicting enableCORS=false + enableXsrfProtection=true
        assert not (
            cfg["server"].get("enableCORS") is False
            and cfg["server"].get("enableXsrfProtection") is True
        )

    def test_all_page_links_exist_with_exact_linux_case(self):
        py_files = [PROJECT_ROOT / "app.py"] + sorted((PROJECT_ROOT / "pages").glob("*.py")) + sorted((PROJECT_ROOT / "src").glob("*.py"))
        checked = 0
        for f in py_files:
            txt = f.read_text(encoding="utf-8")
            for m in re.finditer(r'(?:page_link|switch_page)\(\s*["\']([^"\']+)["\']', txt, re.DOTALL):
                target = m.group(1)
                checked += 1
                cur = PROJECT_ROOT
                for part in Path(target).parts:
                    assert part in {e.name for e in cur.iterdir()}, f"Case/path mismatch: {target} in {f.name}"
                    cur = cur / part
        assert checked >= 3

    def test_checkpoint_is_optimized_for_cloud_and_github(self):
        size_mb = BEST_MODEL_CHECKPOINT.stat().st_size / (1024 * 1024)
        assert size_mb < 15.0, f"Checkpoint too large: {size_mb:.2f} MB"
        ckpt = torch.load(BEST_MODEL_CHECKPOINT, map_location="cpu", weights_only=False)
        assert "model_state_dict" in ckpt
        assert "optimizer_state_dict" not in ckpt

    def test_all_mandatory_deliverables_present_and_non_empty(self):
        deliverables = [
            "app.py",
            "README.md",
            "requirements.txt",
            "models/best_model.pth",
            "assets/system_architecture.png",
            "assets/workflow.png",
            "assets/data_pipeline.png",
            "reports/test_metrics.json",
            "reports/confusion_matrix.png",
            "reports/roc_curves.png",
            "reports/Dermatology_Assistant_Final_Report.pdf",
            "reports/Dermatology_Assistant_Final_Report.docx",
            "reports/Dermatology_Assistant_Presentation.pptx",
            "reports/figures/ui_home.png",
            "reports/figures/ui_analysis.png",
            "reports/figures/ui_gradcam.png",
            "reports/figures/ui_performance.png",
        ]
        for rel in deliverables:
            p = PROJECT_ROOT / rel
            assert p.exists() and p.stat().st_size > 0, f"Missing or empty deliverable: {rel}"

    def test_interactive_3d_models_render_valid_html(self):
        from src.interactive_3d_models import (
            render_3d_human_body_atlas,
            render_3d_skin_layers_model,
            render_3d_dermoscope_cnn_model,
        )
        captured = []
        with patch("src.interactive_3d_models.components.html", side_effect=lambda html, **kw: captured.append(html)):
            render_3d_human_body_atlas(compact=True)
            render_3d_human_body_atlas(compact=False)
            render_3d_skin_layers_model()
            render_3d_dermoscope_cnn_model()
        assert len(captured) == 4
        assert all("<canvas" in h and "requestAnimationFrame" in h for h in captured)

    def test_dark_mode_stylesheet_and_toggle_helpers(self):
        dark_css = PROJECT_ROOT / "assets" / "dark_theme.css"
        assert dark_css.exists() and dark_css.stat().st_size > 1000
        css_txt = dark_css.read_text(encoding="utf-8")
        assert ".risk-card-high" in css_txt and "[data-testid=\"stSelectbox\"]" in css_txt and "[data-testid=\"stToast\"]" in css_txt
