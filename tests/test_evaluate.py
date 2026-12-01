"""
Automated unit tests for Model Evaluation System and Rubric Compliance.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import (
    compute_confusion_matrix,
    compute_roc_curve_and_auc,
    compute_comprehensive_metrics,
)
from src.config import (
    TRAIN_METADATA_CSV,
    VAL_METADATA_CSV,
    TEST_METADATA_CSV,
    CLASS_MAP,
    CLASS_NAMES,
)


class TestModelEvaluationSystem(unittest.TestCase):
    """Exhaustive test suite for evaluation mathematics, rubric metrics, and leakage checks."""

    def test_confusion_matrix_shape_and_values(self):
        y_true = np.array([0, 1, 2, 3, 4, 5, 6, 0, 1])
        y_pred = np.array([0, 1, 2, 3, 4, 5, 6, 1, 1])
        cm = compute_confusion_matrix(y_true, y_pred, num_classes=7)
        self.assertEqual(cm.shape, (7, 7))
        self.assertEqual(cm[0, 0], 1)
        self.assertEqual(cm[0, 1], 1)
        self.assertEqual(cm[1, 1], 2)
        self.assertEqual(int(np.sum(cm)), 9)

    def test_roc_auc_perfect_classifier(self):
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_score = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
        fpr, tpr, auc_val, is_valid = compute_roc_curve_and_auc(y_true, y_score)
        self.assertTrue(is_valid)
        self.assertAlmostEqual(auc_val, 1.0, places=2)

    def test_roc_auc_chance_classifier(self):
        y_true = np.array([1, 0, 1, 0, 1, 0])
        y_score = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])  # all identical scores
        fpr, tpr, auc_val, is_valid = compute_roc_curve_and_auc(y_true, y_score)
        self.assertFalse(is_valid)
        self.assertAlmostEqual(auc_val, 0.5, places=2)

    def test_comprehensive_metrics_structure(self):
        y_true = np.array([0, 1, 2, 3, 4, 5, 6])
        y_pred = np.array([0, 1, 2, 3, 4, 5, 6])
        y_probs = np.eye(7)
        codes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

        metrics = compute_comprehensive_metrics(y_true, y_pred, y_probs, class_codes=codes)
        self.assertIn("overall_accuracy", metrics)
        self.assertIn("balanced_accuracy", metrics)
        self.assertIn("macro_precision", metrics)
        self.assertIn("macro_recall", metrics)
        self.assertIn("macro_f1", metrics)
        self.assertIn("weighted_f1", metrics)
        self.assertIn("macro_roc_auc", metrics)
        self.assertIn("melanoma_risk_analysis", metrics)

        # On perfect predictions
        self.assertEqual(metrics["overall_accuracy"], 1.0)
        self.assertEqual(metrics["balanced_accuracy"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["melanoma_risk_analysis"]["false_negatives"], 0)
        self.assertEqual(metrics["melanoma_risk_analysis"]["true_positives"], 1)

    def test_melanoma_safety_risk_triage(self):
        # 10 samples, 2 melanomas (class 4), but both predicted as class 5 (nv)
        y_true = np.array([4, 4, 5, 5, 5, 5, 5, 5, 5, 5])
        y_pred = np.array([5, 5, 5, 5, 5, 5, 5, 5, 5, 5])
        y_probs = np.zeros((10, 7))
        y_probs[:, 5] = 1.0
        codes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

        metrics = compute_comprehensive_metrics(y_true, y_pred, y_probs, class_codes=codes)
        mel_analysis = metrics["melanoma_risk_analysis"]
        self.assertEqual(mel_analysis["total_actual_melanoma"], 2)
        self.assertEqual(mel_analysis["true_positives"], 0)
        self.assertEqual(mel_analysis["false_negatives"], 2)
        self.assertEqual(mel_analysis["sensitivity_recall"], 0.0)
        self.assertEqual(mel_analysis["miss_rate_fnr"], 1.0)
        self.assertIn("CRITICAL WARNING", mel_analysis["safety_verdict"])

    def test_untouched_test_partition_leakage(self):
        """Verify strict zero lesion overlap between train, val, and test partitions."""
        train_df = pd.read_csv(TRAIN_METADATA_CSV)
        val_df = pd.read_csv(VAL_METADATA_CSV)
        test_df = pd.read_csv(TEST_METADATA_CSV)

        train_lesions = set(train_df["lesion_id"])
        val_lesions = set(val_df["lesion_id"])
        test_lesions = set(test_df["lesion_id"])

        self.assertEqual(len(train_lesions.intersection(test_lesions)), 0, "Leakage between train and test!")
        self.assertEqual(len(val_lesions.intersection(test_lesions)), 0, "Leakage between val and test!")
        self.assertEqual(len(train_lesions.intersection(val_lesions)), 0, "Leakage between train and val!")

    def test_generated_reports_artifacts_exist_and_valid(self):
        """Ensure all required artifact files exist and are populated."""
        reports_dir = PROJECT_ROOT / "reports"
        required_files = [
            "model_evaluation.md",
            "error_analysis.md",
            "test_metrics.json",
            "classification_report.csv",
            "confusion_matrix.png",
            "training_curves.png",
            "roc_curves.png",
            "per_class_metrics.png",
            "class_distribution.png",
        ]

        for fname in required_files:
            fpath = reports_dir / fname
            self.assertTrue(fpath.exists(), f"Missing required artifact: {fname}")
            self.assertGreater(fpath.stat().st_size, 0, f"Artifact is empty: {fname}")

        # Validate JSON content against current sealed test split
        expected_test_count = len(pd.read_csv(TEST_METADATA_CSV))
        with open(reports_dir / "test_metrics.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertEqual(data["total_test_samples"], expected_test_count)
            self.assertIn("overall_accuracy", data)
            self.assertIn("melanoma_risk_analysis", data)

        # Validate CSV content
        df = pd.read_csv(reports_dir / "classification_report.csv")
        self.assertIn("class_code", df.columns)
        self.assertIn("precision", df.columns)
        self.assertIn("recall_sensitivity", df.columns)
        self.assertIn("f1_score", df.columns)


if __name__ == "__main__":
    unittest.main()
