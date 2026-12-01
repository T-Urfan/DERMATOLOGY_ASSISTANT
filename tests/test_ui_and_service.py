"""
Automated unit tests for Streamlit prediction service, validation, and multi-page integrity.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import io
import py_compile
import unittest
from pathlib import Path
from PIL import Image
import numpy as np

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction_service import (
    validate_uploaded_file,
    predict_lesion,
    load_cached_model,
    HIGH_PRIORITY_CLASSES,
)
from src.config import BEST_MODEL_CHECKPOINT


class MockUploadedFile:
    """Mock Streamlit UploadedFile class for testing validation logic."""
    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class TestStreamlitAppIntegrity(unittest.TestCase):
    """Test suite for prediction service, validation robustness, and page syntax."""

    def test_model_checkpoint_existence(self):
        """Ensure best_model.pth exists and is readable."""
        self.assertTrue(BEST_MODEL_CHECKPOINT.exists(), "best_model.pth is missing!")
        self.assertGreater(BEST_MODEL_CHECKPOINT.stat().st_size, 1000)

    def test_load_cached_model(self):
        """Verify model loads and is set to eval mode."""
        model, device = load_cached_model()
        self.assertFalse(model.training, "Model must be in eval() mode for inference.")

    def test_validate_uploaded_file_valid_image(self):
        """Test valid JPG image upload."""
        im = Image.new("RGB", (300, 300), color=(100, 150, 200))
        buf = io.BytesIO()
        im.save(buf, format="JPEG")
        mock_file = MockUploadedFile("test_lesion.jpg", buf.getvalue())

        is_valid, err, pil_img = validate_uploaded_file(mock_file)
        self.assertTrue(is_valid)
        self.assertIsNone(err)
        self.assertIsNotNone(pil_img)
        self.assertEqual(pil_img.size, (300, 300))

    def test_validate_uploaded_file_unsupported_format(self):
        """Test rejection of non-image file extensions."""
        mock_file = MockUploadedFile("document.pdf", b"%PDF-1.4...")
        is_valid, err, pil_img = validate_uploaded_file(mock_file)
        self.assertFalse(is_valid)
        self.assertIn("Unsupported file format", err)
        self.assertIsNone(pil_img)

    def test_validate_uploaded_file_empty(self):
        """Test rejection of empty 0-byte file."""
        mock_file = MockUploadedFile("empty.png", b"")
        is_valid, err, pil_img = validate_uploaded_file(mock_file)
        self.assertFalse(is_valid)
        self.assertIn("empty", err)

    def test_validate_uploaded_file_corrupted(self):
        """Test rejection of corrupted image payload."""
        mock_file = MockUploadedFile("corrupted.jpg", b"\xFF\xD8\xFF\xE0garbagebytesnotanimage")
        is_valid, err, pil_img = validate_uploaded_file(mock_file)
        self.assertFalse(is_valid)
        self.assertIn("Image decoding failed", err)

    def test_validate_uploaded_file_too_small(self):
        """Test rejection of tiny images (<32x32)."""
        tiny_im = Image.new("RGB", (16, 16), color=(255, 0, 0))
        buf = io.BytesIO()
        tiny_im.save(buf, format="PNG")
        mock_file = MockUploadedFile("tiny.png", buf.getvalue())

        is_valid, err, pil_img = validate_uploaded_file(mock_file)
        self.assertFalse(is_valid)
        self.assertIn("dimensions", err)

    def test_predict_lesion_structure_and_types(self):
        """Execute real model forward pass and verify full dictionary contract."""
        sample_path = PROJECT_ROOT / "data" / "samples" / "sample_lesion_1.jpg"
        if sample_path.exists():
            test_img = Image.open(sample_path)
        else:
            # Create synthetic textured image with high variance
            arr = np.random.randint(50, 200, (224, 224, 3), dtype=np.uint8)
            test_img = Image.fromarray(arr)
        res = predict_lesion(test_img)

        # Check required fields
        self.assertIn("predicted_code", res)
        self.assertIn("predicted_name", res)
        self.assertIn("confidence", res)
        self.assertIn("confidence_percentage", res)
        self.assertIn("ordered_breakdown", res)
        self.assertIn("referral", res)
        self.assertIn("all_probabilities", res)
        self.assertIn("disclaimer", res)

        # Check probability bounds
        self.assertEqual(len(res["ordered_breakdown"]), 7)
        prob_sum = sum(res["all_probabilities"].values())
        self.assertAlmostEqual(prob_sum, 1.0, places=2)

        # Verify referral structure
        ref = res["referral"]
        self.assertIn("tier", ref)
        self.assertIn("flag", ref)
        self.assertIn("action", ref)

    def test_all_pages_compilation_and_syntax(self):
        """Verify all Streamlit app files compile cleanly with zero SyntaxErrors."""
        app_files = [
            PROJECT_ROOT / "app.py",
            PROJECT_ROOT / "pages" / "1_🔬_Lesion_Analysis.py",
            PROJECT_ROOT / "pages" / "2_📘_Model_Information.py",
            PROJECT_ROOT / "pages" / "3_📊_Model_Performance.py",
            PROJECT_ROOT / "pages" / "4_ℹ️_About_Project.py",
            PROJECT_ROOT / "src" / "ui_components.py",
            PROJECT_ROOT / "src" / "prediction_service.py",
        ]

        for py_file in app_files:
            self.assertTrue(py_file.exists(), f"File {py_file} does not exist!")
            # Attempt compilation
            compiled = py_compile.compile(str(py_file), doraise=True)
            self.assertIsNotNone(compiled)


if __name__ == "__main__":
    unittest.main()
