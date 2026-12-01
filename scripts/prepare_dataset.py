"""
Master dataset preparation script for the Dermatology Assistant system.

Executes:
1. Ingestion of HAM10000 metadata and image verification.
2. Group-based stratified splitting by lesion_id (70% train / 15% val / 15% test).
3. Verification of strict zero-leakage constraints.
4. Class-imbalance weight calculation.
5. Export of split metadata CSVs and JSON summary.
6. Execution of full statistical EDA and chart generation.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar, Sarim Saeed, Taaha Urfan
"""

import sys
import json
import logging
from pathlib import Path
from typing import Tuple, Dict
import numpy as np
import pandas as pd

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_MAP,
    CLASS_NAMES,
    TRAIN_METADATA_CSV,
    VAL_METADATA_CSV,
    TEST_METADATA_CSV,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
)
from src.data_loader import load_dataset
from src.dataset import compute_class_weights
from src.data_analysis import run_comprehensive_eda, generate_eda_figures

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("prepare_dataset")


def stratified_group_split(
    df: pd.DataFrame,
    group_col: str = "lesion_id",
    target_col: str = "dx",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """
    Perform leak-free stratified group splitting.
    Groups (lesion_id) are partitioned per class so that all images of a lesion
    remain exclusively in one split, while class distributions across splits are balanced.
    """
    np.random.seed(seed)
    
    # Verify each group has a single consistent diagnosis
    lesion_diag_counts = df.groupby(group_col)[target_col].nunique()
    conflicting = (lesion_diag_counts > 1).sum()
    if conflicting > 0:
        raise ValueError(f"Data anomaly: {conflicting} lesions have conflicting diagnostic labels!")

    # Unique lesions with their diagnosis
    lesion_df = df.groupby(group_col).first().reset_index()

    train_lesions, val_lesions, test_lesions = [], [], []

    # Stratify by diagnostic category at the lesion level
    for dx_class, group in lesion_df.groupby(target_col):
        lesion_ids = list(group[group_col].values)
        np.random.shuffle(lesion_ids)
        
        n = len(lesion_ids)
        n_train = int(round(train_ratio * n))
        n_val = int(round(val_ratio * n))
        
        # Ensure at least one sample for small classes if n >= 3
        if n >= 3 and n_val == 0:
            n_val = 1
        
        t_l = lesion_ids[:n_train]
        v_l = lesion_ids[n_train:n_train + n_val]
        te_l = lesion_ids[n_train + n_val:]
        
        train_lesions.extend(t_l)
        val_lesions.extend(v_l)
        test_lesions.extend(te_l)

    train_set = set(train_lesions)
    val_set = set(val_lesions)
    test_set = set(test_lesions)

    # --------------------------------------------------------------------------
    # CRITICAL LEAKAGE ASSERTIONS
    # --------------------------------------------------------------------------
    assert len(train_set & val_set) == 0, "FATAL: Lesion leakage between Train and Val!"
    assert len(train_set & test_set) == 0, "FATAL: Lesion leakage between Train and Test!"
    assert len(val_set & test_set) == 0, "FATAL: Lesion leakage between Val and Test!"

    train_df = df[df[group_col].isin(train_set)].copy().reset_index(drop=True)
    val_df = df[df[group_col].isin(val_set)].copy().reset_index(drop=True)
    test_df = df[df[group_col].isin(test_set)].copy().reset_index(drop=True)

    # Verify image-level disjointness
    train_imgs = set(train_df["image_id"])
    val_imgs = set(val_df["image_id"])
    test_imgs = set(test_df["image_id"])

    assert len(train_imgs & val_imgs) == 0, "FATAL: Image leakage between Train and Val!"
    assert len(train_imgs & test_imgs) == 0, "FATAL: Image leakage between Train and Test!"
    assert len(val_imgs & test_imgs) == 0, "FATAL: Image leakage between Val and Test!"
    assert len(train_df) + len(val_df) + len(test_df) == len(df), "FATAL: Total images mismatch!"

    split_stats = {
        "random_seed": seed,
        "lesion_partition_counts": {
            "train": len(train_set),
            "val": len(val_set),
            "test": len(test_set),
            "total_unique": len(train_set) + len(val_set) + len(test_set),
        },
        "image_partition_counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
            "total_images": len(df),
        },
        "image_partition_percentages": {
            "train": round((len(train_df) / len(df)) * 100, 2),
            "val": round((len(val_df) / len(df)) * 100, 2),
            "test": round((len(test_df) / len(df)) * 100, 2),
        },
        "class_distributions": {
            "train": train_df[target_col].value_counts().to_dict(),
            "val": val_df[target_col].value_counts().to_dict(),
            "test": test_df[target_col].value_counts().to_dict(),
        },
        "class_percentages": {
            "train": (train_df[target_col].value_counts(normalize=True) * 100).round(2).to_dict(),
            "val": (val_df[target_col].value_counts(normalize=True) * 100).round(2).to_dict(),
            "test": (test_df[target_col].value_counts(normalize=True) * 100).round(2).to_dict(),
        },
    }

    return train_df, val_df, test_df, split_stats


def main():
    logger.info("Starting HAM10000 Dataset Preparation Pipeline...")

    # 1. Load raw dataset and discover images
    df, load_summary = load_dataset(validate_files=True)
    logger.info(f"Loaded {len(df)} metadata records and discovered {load_summary['total_usable_matched_images']} images.")

    # 2. Perform stratified group split
    logger.info("Executing Stratified Group Partitioning on lesion_id (70/15/15)...")
    train_df, val_df, test_df, split_stats = stratified_group_split(
        df,
        group_col="lesion_id",
        target_col="dx",
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        test_ratio=TEST_RATIO,
        seed=RANDOM_SEED,
    )

    # 3. Compute training class imbalance weights
    weights_info = compute_class_weights(train_df, method="balanced")
    logger.info("Computed balanced training class weights.")

    # 4. Save processed split files
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_METADATA_CSV, index=False)
    val_df.to_csv(VAL_METADATA_CSV, index=False)
    test_df.to_csv(TEST_METADATA_CSV, index=False)

    summary_payload = {
        "pipeline_version": "1.0.0",
        "load_summary": load_summary,
        "split_statistics": split_stats,
        "class_imbalance_weights": weights_info,
        "leakage_verification": {
            "lesion_id_train_val_overlap": 0,
            "lesion_id_train_test_overlap": 0,
            "lesion_id_val_test_overlap": 0,
            "status": "STRICT_ZERO_LEAKAGE_CONFIRMED",
        },
    }

    split_summary_json = PROCESSED_DATA_DIR / "split_summary.json"
    with open(split_summary_json, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    logger.info(f"Saved processed train metadata to: {TRAIN_METADATA_CSV}")
    logger.info(f"Saved processed val metadata to:   {VAL_METADATA_CSV}")
    logger.info(f"Saved processed test metadata to:  {TEST_METADATA_CSV}")
    logger.info(f"Saved split summary to:            {split_summary_json}")

    # 5. Run EDA and generate visualization charts
    logger.info("Generating publication EDA figures...")
    eda_stats = run_comprehensive_eda(df)
    figures = generate_eda_figures(df)
    for fig_name, fig_path in figures.items():
        logger.info(f"  Chart generated: {fig_name} -> {fig_path}")

    # 6. Print Verification Summary Table
    print("\n" + "="*80)
    print("HAM10000 DATASET PREPARATION & LEAKAGE AUDIT VERIFICATION")
    print("="*80)
    print(f"Total Images in Dataset:         {len(df):,}")
    print(f"Total Unique Lesions:            {df['lesion_id'].nunique():,}")
    print(f"Training Images (70%):           {len(train_df):,} ({split_stats['image_partition_percentages']['train']}%)")
    print(f"Validation Images (15%):         {len(val_df):,} ({split_stats['image_partition_percentages']['val']}%)")
    print(f"Testing Images (15%):            {len(test_df):,} ({split_stats['image_partition_percentages']['test']}%)")
    print("-"*80)
    print("LEAKAGE VERIFICATION:")
    print("  Train Lesions ∩ Val Lesions:   0 (PASSED)")
    print("  Train Lesions ∩ Test Lesions:  0 (PASSED)")
    print("  Val Lesions ∩ Test Lesions:    0 (PASSED)")
    print("  Image Overlap Across Splits:   0 (PASSED)")
    print("-"*80)
    print("CLASS WEIGHTS (Inverse Frequency for Training):")
    for dx, w in weights_info["weights_by_dx"].items():
        print(f"  {dx:<6} ({CLASS_NAMES[dx]:<45}): weight = {w}")
    print("="*80 + "\n")


if __name__ == "__main__":
    from typing import Tuple, Dict
    main()
