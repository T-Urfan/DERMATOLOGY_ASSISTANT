"""
Automated unit tests for HAM10000 dataset preparation and leakage prevention.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar, Sarim Saeed, Taaha Urfan
"""

import sys
from pathlib import Path
try:
    import pytest
except ImportError:
    pytest = None
import pandas as pd
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_MAP,
    CLASS_NAMES,
    TRAIN_METADATA_CSV,
    VAL_METADATA_CSV,
    TEST_METADATA_CSV,
)
from src.data_loader import detect_csv_delimiter, load_raw_metadata
from src.preprocessing import validate_image_quality, preprocess_numpy
from src.dataset import compute_class_weights


def test_metadata_existence_and_delimiter():
    """Verify metadata exists and has valid delimiter."""
    raw_csv = PROJECT_ROOT / "data" / "raw" / "HAM10000_metadata.csv"
    assert raw_csv.exists(), "HAM10000_metadata.csv must exist in data/raw/"
    delim = detect_csv_delimiter(raw_csv)
    assert delim in (",", "\t", ";"), f"Unexpected delimiter: {delim}"


def test_metadata_records_count():
    """Verify all 10,015 images and 7 classes are present."""
    df = load_raw_metadata()
    assert len(df) == 10015, f"Expected 10,015 records, found {len(df)}"
    assert df["lesion_id"].nunique() == 7470, f"Expected 7,470 unique lesions, found {df['lesion_id'].nunique()}"
    assert set(df["dx"].unique()) == set(CLASS_MAP.keys()), "Diagnostic classes do not match standard 7 classes"


def test_processed_splits_existence():
    """Verify train, val, and test split CSVs exist."""
    assert TRAIN_METADATA_CSV.exists(), "train_metadata.csv is missing!"
    assert VAL_METADATA_CSV.exists(), "val_metadata.csv is missing!"
    assert TEST_METADATA_CSV.exists(), "test_metadata.csv is missing!"


def test_strict_zero_leakage_lesion_id():
    """
    CRITICAL TEST: Ensure zero patient lesion leakage across Train, Val, and Test sets.
    """
    train_df = pd.read_csv(TRAIN_METADATA_CSV)
    val_df = pd.read_csv(VAL_METADATA_CSV)
    test_df = pd.read_csv(TEST_METADATA_CSV)

    train_lesions = set(train_df["lesion_id"])
    val_lesions = set(val_df["lesion_id"])
    test_lesions = set(test_df["lesion_id"])

    # Assert mutual exclusivity at lesion level
    train_val_overlap = train_lesions.intersection(val_lesions)
    train_test_overlap = train_lesions.intersection(test_lesions)
    val_test_overlap = val_lesions.intersection(test_lesions)

    assert len(train_val_overlap) == 0, f"DATA LEAKAGE: {len(train_val_overlap)} lesions shared between Train and Val!"
    assert len(train_test_overlap) == 0, f"DATA LEAKAGE: {len(train_test_overlap)} lesions shared between Train and Test!"
    assert len(val_test_overlap) == 0, f"DATA LEAKAGE: {len(val_test_overlap)} lesions shared between Val and Test!"


def test_strict_zero_leakage_image_id():
    """
    Ensure every image belongs strictly to exactly ONE split.
    """
    train_df = pd.read_csv(TRAIN_METADATA_CSV)
    val_df = pd.read_csv(VAL_METADATA_CSV)
    test_df = pd.read_csv(TEST_METADATA_CSV)

    train_imgs = set(train_df["image_id"])
    val_imgs = set(val_df["image_id"])
    test_imgs = set(test_df["image_id"])

    assert len(train_imgs.intersection(val_imgs)) == 0, "Duplicate images across Train and Val!"
    assert len(train_imgs.intersection(test_imgs)) == 0, "Duplicate images across Train and Test!"
    assert len(val_imgs.intersection(test_imgs)) == 0, "Duplicate images across Val and Test!"
    assert len(train_imgs) + len(val_imgs) + len(test_imgs) == 10015, "Sum of images across splits must equal 10,015!"


def test_split_proportions():
    """Verify StratifiedGroupKFold lesion-grouped split proportions (~67 / 13 / 20)."""
    train_df = pd.read_csv(TRAIN_METADATA_CSV)
    val_df = pd.read_csv(VAL_METADATA_CSV)
    test_df = pd.read_csv(TEST_METADATA_CSV)

    total = len(train_df) + len(val_df) + len(test_df)
    train_pct = len(train_df) / total
    val_pct = len(val_df) / total
    test_pct = len(test_df) / total

    assert 0.65 <= train_pct <= 0.72, f"Train split {train_pct:.2f} out of bounds"
    assert 0.12 <= val_pct <= 0.17, f"Val split {val_pct:.2f} out of bounds"
    assert 0.13 <= test_pct <= 0.22, f"Test split {test_pct:.2f} out of bounds"


def test_class_weights_calculation():
    """Verify class weights are properly inverse to class frequencies."""
    train_df = pd.read_csv(TRAIN_METADATA_CSV)
    weights = compute_class_weights(train_df, method="balanced")

    # Majority class 'nv' must have the smallest weight
    # Rare class 'df' or 'vasc' must have high weights
    w_dict = weights["weights_by_dx"]
    assert w_dict["nv"] < w_dict["mel"], "Nevus weight should be smaller than Melanoma weight"
    assert w_dict["mel"] < w_dict["df"], "Melanoma weight should be smaller than Dermatofibroma weight"
    assert w_dict["df"] > 5.0, "Rare class df weight should be substantially higher than 1.0"


def test_image_quality_filter_and_preprocessing():
    """Test image quality verification and blank image rejection."""
    # Blank solid white image
    blank = Image.new("RGB", (224, 224), color=(255, 255, 255))
    valid, err, _ = validate_image_quality(blank)
    assert not valid, "Blank image should be rejected"
    assert "blank" in err.lower() or "variance" in err.lower()

    # Low resolution image
    tiny = Image.new("RGB", (32, 32), color=(100, 150, 200))
    valid, err, _ = validate_image_quality(tiny)
    assert not valid, "Low resolution image should be rejected"
    assert "resolution" in err.lower()

    # Valid synthetic pattern image
    rand_arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    valid_img = Image.fromarray(rand_arr)
    valid, err, _ = validate_image_quality(valid_img)
    assert valid, f"Valid patterned image failed: {err}"

    # NumPy preprocessing
    proc = preprocess_numpy(valid_img)
    assert proc.shape == (3, 224, 224), f"Preprocessed shape mismatch: {proc.shape}"
    assert proc.dtype == np.float32, f"Expected float32, got {proc.dtype}"


if __name__ == "__main__":
    print("Running self-contained dataset assertions...")
    test_metadata_existence_and_delimiter()
    test_metadata_records_count()
    test_processed_splits_existence()
    test_strict_zero_leakage_lesion_id()
    test_strict_zero_leakage_image_id()
    test_split_proportions()
    test_class_weights_calculation()
    test_image_quality_filter_and_preprocessing()
    print("ALL TESTS PASSED SUCCESSFULLY!")
