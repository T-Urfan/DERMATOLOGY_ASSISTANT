"""
Exploratory Data Analysis (EDA) module for HAM10000 dataset.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar, Sarim Saeed, Taaha Urfan
"""

import json
from pathlib import Path
from typing import Dict, Optional, Union
import matplotlib
matplotlib.use("Agg")  # Headless backend for server/CLI environments
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

try:
    from src.config import (
        CLASS_MAP,
        CLASS_NAMES,
        RISK_MAPPING,
        BASE_DIR,
    )
    from src.data_loader import load_dataset
except ImportError:
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from src.config import (
        CLASS_MAP,
        CLASS_NAMES,
        RISK_MAPPING,
        BASE_DIR,
    )
    from src.data_loader import load_dataset


REPORTS_FIGURES_DIR = BASE_DIR / "reports" / "figures"
REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def run_comprehensive_eda(df: Optional[pd.DataFrame] = None) -> Dict:
    """
    Perform deep statistical analysis on the HAM10000 dataset.
    
    Returns:
        dict: Complete statistical analysis dictionary.
    """
    if df is None:
        df, _ = load_dataset(validate_files=False)

    total_images = len(df)
    unique_lesions = int(df["lesion_id"].nunique())

    # 1. Class Distribution
    class_counts = df["dx"].value_counts().to_dict()
    class_percentages = (df["dx"].value_counts(normalize=True) * 100).round(2).to_dict()

    class_stats = []
    for dx in ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]:
        count = class_counts.get(dx, 0)
        pct = class_percentages.get(dx, 0.0)
        risk = RISK_MAPPING.get(dx, {}).get("tier", "Unknown")
        name = CLASS_NAMES.get(dx, dx)
        class_stats.append({
            "dx": dx,
            "name": name,
            "count": count,
            "percentage": pct,
            "risk_tier": risk,
        })

    # 2. Lesion Multi-image distribution (The Data Leakage Risk factor)
    images_per_lesion = df["lesion_id"].value_counts()
    lesions_single_image = int((images_per_lesion == 1).sum())
    lesions_multiple_images = int((images_per_lesion > 1).sum())
    max_images_for_one_lesion = int(images_per_lesion.max())

    multi_image_distribution = images_per_lesion.value_counts().sort_index().to_dict()

    # 3. Missing Value Analysis
    missing_analysis = {}
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        null_pct = round((null_count / total_images) * 100, 2)
        missing_analysis[col] = {
            "missing_count": null_count,
            "missing_percentage": null_pct,
        }

    # 4. Demographic Breakdown
    # Age stats
    valid_ages = df["age"].dropna().astype(float)
    age_stats = {
        "mean": round(float(valid_ages.mean()), 1),
        "median": round(float(valid_ages.median()), 1),
        "std": round(float(valid_ages.std()), 1),
        "min": float(valid_ages.min()),
        "max": float(valid_ages.max()),
        "missing_count": int(df["age"].isna().sum()),
    }

    # Sex distribution
    sex_distribution = df["sex"].fillna("unknown").value_counts().to_dict()

    # Localization distribution
    localization_distribution = df["localization"].fillna("unknown").value_counts().to_dict()

    # Diagnostic confirmation type (dx_type)
    dx_type_distribution = df["dx_type"].value_counts().to_dict() if "dx_type" in df.columns else {}

    results = {
        "total_images": total_images,
        "unique_lesions": unique_lesions,
        "class_stats": class_stats,
        "lesion_multi_image_stats": {
            "single_image_lesions": lesions_single_image,
            "multiple_image_lesions": lesions_multiple_images,
            "max_images_per_lesion": max_images_for_one_lesion,
            "distribution_table": multi_image_distribution,
        },
        "missing_analysis": missing_analysis,
        "age_stats": age_stats,
        "sex_distribution": sex_distribution,
        "localization_distribution": localization_distribution,
        "dx_type_distribution": dx_type_distribution,
    }

    return results


def generate_eda_figures(df: Optional[pd.DataFrame] = None, save_dir: Optional[Path] = None):
    """
    Generate and save publication-quality visual EDA charts.
    """
    if df is None:
        df, _ = load_dataset(validate_files=False)
    if save_dir is None:
        save_dir = REPORTS_FIGURES_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # --------------------------------------------------------------------------
    # Figure 1: Class Imbalance Distribution
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    dx_order = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
    labels = [f"{dx.upper()}\n({CLASS_NAMES[dx].split('/')[0].strip()})" for dx in dx_order]
    counts = [df["dx"].value_counts().get(dx, 0) for dx in dx_order]
    colors = ["#4C72B0", "#C44E52", "#55A868", "#E15759", "#EDC948", "#76B7B2", "#B07AA1"]

    bars = ax1.bar(labels, counts, color=colors, edgecolor="black", alpha=0.85)
    ax1.set_title("HAM10000 Diagnostic Class Frequency (Total = 10,015)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Number of Dermatoscopic Images", fontsize=11)
    ax1.grid(axis="y", linestyle="--", alpha=0.7)

    # Annotate counts and percentages on bars
    for bar, count in zip(bars, counts):
        pct = (count / len(df)) * 100
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 80,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold"
        )
    ax1.set_ylim(0, max(counts) * 1.15)

    # Donut chart
    ax2.pie(
        counts,
        labels=[dx.upper() for dx in dx_order],
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.8,
        wedgeprops=dict(width=0.4, edgecolor="white"),
    )
    ax2.set_title("Proportional Class Breakdown", fontsize=13, fontweight="bold")

    plt.tight_layout()
    fig1_path = save_dir / "class_imbalance.png"
    plt.savefig(fig1_path, dpi=300)
    plt.close()

    # --------------------------------------------------------------------------
    # Figure 2: Images Per Lesion (Data Leakage Demonstration)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    images_per_lesion = df["lesion_id"].value_counts()
    freq_counts = images_per_lesion.value_counts().sort_index()

    ax.bar(
        [str(x) for x in freq_counts.index],
        freq_counts.values,
        color="#2B5C8F",
        edgecolor="black",
        alpha=0.85
    )
    ax.set_title("Distribution of Acquisitions per Unique Lesion ID", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Dermatoscopic Images Associated with the Same Lesion", fontsize=11)
    ax.set_ylabel("Number of Unique Lesions", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    for i, v in enumerate(freq_counts.values):
        ax.text(i, v + 50, f"{v:,}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    fig2_path = save_dir / "images_per_lesion.png"
    plt.savefig(fig2_path, dpi=300)
    plt.close()

    # --------------------------------------------------------------------------
    # Figure 3: Demographics Breakdown (Age, Sex, Anatomical Sites)
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Age Histogram
    valid_ages = df["age"].dropna().astype(float)
    axes[0].hist(valid_ages, bins=16, color="#4E79A7", edgecolor="black", alpha=0.85)
    axes[0].set_title("Patient Age Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Age (Years)", fontsize=10)
    axes[0].set_ylabel("Patient Images", fontsize=10)
    axes[0].axvline(valid_ages.median(), color="red", linestyle="--", label=f"Median: {valid_ages.median():.0f}")
    axes[0].legend()

    # Sex Bar Chart
    sex_counts = df["sex"].fillna("unknown").value_counts()
    axes[1].bar(sex_counts.index.str.capitalize(), sex_counts.values, color=["#59A14F", "#EDC948", "#BAB0AC"], edgecolor="black")
    axes[1].set_title("Patient Biological Sex", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Count", fontsize=10)
    for i, v in enumerate(sex_counts.values):
        axes[1].text(i, v + 50, f"{v:,}", ha="center", va="bottom", fontweight="bold")

    # Anatomical Localization (Top 8 sites)
    loc_counts = df["localization"].fillna("unknown").value_counts().head(8)
    axes[2].barh(loc_counts.index.str.capitalize()[::-1], loc_counts.values[::-1], color="#E15759", edgecolor="black")
    axes[2].set_title("Top Anatomical Localizations", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Count", fontsize=10)

    plt.tight_layout()
    fig3_path = save_dir / "demographics.png"
    plt.savefig(fig3_path, dpi=300)
    plt.close()

    return {
        "class_imbalance": fig1_path,
        "images_per_lesion": fig2_path,
        "demographics": fig3_path,
    }


if __name__ == "__main__":
    eda_stats = run_comprehensive_eda()
    print("\n--- EDA STATS SUMMARY ---")
    print(f"Total Images: {eda_stats['total_images']}")
    print(f"Unique Lesions: {eda_stats['unique_lesions']}")
    print(f"Single-image lesions: {eda_stats['lesion_multi_image_stats']['single_image_lesions']}")
    print(f"Multi-image lesions:  {eda_stats['lesion_multi_image_stats']['multiple_image_lesions']}")
    
    figs = generate_eda_figures()
    print("Generated figures:")
    for name, path in figs.items():
        print(f"  {name}: {path}")
