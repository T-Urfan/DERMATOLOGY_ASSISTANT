"""
Script to generate and populate notebooks/01_dataset_exploration.ipynb
with executable code cells, markdown explanations, and genuine analysis.
"""

import json
from pathlib import Path

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# AI2002: Artificial Intelligence – Fall 2026\n",
            "## Dermatology Assistant: Skin Lesion Classification and Risk Assessment System\n",
            "### Notebook 01: Exploratory Data Analysis & Leak-Free Dataset Partitioning\n",
            "**Group Members:**\n",
            "- Abdullah Mohzar (24i3124)\n",
            "- Sarim Saeed (24i3069)\n",
            "- Taaha Urfan (24i3083)\n\n",
            "**Project Category:** Path A – Software-Based AI Project  \n",
            "**Dataset:** HAM10000 (ISIC 2018 Task 3 - Harvard Dataverse & Kaggle)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 1. Environment Setup & Library Imports\n",
            "We initialize paths, configuration constants, and required data science libraries."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import sys\n",
            "import json\n",
            "from pathlib import Path\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "\n",
            "# Ensure project root is accessible\n",
            "ROOT_DIR = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n",
            "if str(ROOT_DIR) not in sys.path:\n",
            "    sys.path.insert(0, str(ROOT_DIR))\n",
            "\n",
            "from src.config import CLASS_MAP, CLASS_NAMES, RISK_MAPPING, RAW_METADATA_CSV\n",
            "from src.data_loader import load_dataset\n",
            "from src.dataset import compute_class_weights\n",
            "print('Environment and modules loaded successfully!')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 2. Ingest Dataset Metadata and Inspect Structure\n",
            "Load the 10,015 records from the raw metadata and verify columns."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "df, summary = load_dataset(validate_files=False)\n",
            "print(f'Total Ingested Metadata Records: {len(df):,}')\n",
            "print(f'Total Unique Lesions:           {df[\"lesion_id\"].nunique():,}')\n",
            "df.head(10)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 3. Seven-Class Diagnostic Taxonomy & Class Imbalance\n",
            "Examine sample frequencies across the 7 HAM10000 diagnostic categories."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "class_counts = df['dx'].value_counts()\n",
            "class_pcts = df['dx'].value_counts(normalize=True) * 100\n",
            "summary_table = pd.DataFrame({\n",
            "    'Diagnostic Code': class_counts.index,\n",
            "    'Clinical Diagnostic Name': [CLASS_NAMES[c] for c in class_counts.index],\n",
            "    'Risk Tier': [RISK_MAPPING[c]['tier'] for c in class_counts.index],\n",
            "    'Count': class_counts.values,\n",
            "    'Percentage (%)': class_pcts.round(2).values\n",
            "})\n",
            "summary_table"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(12, 5))\n",
            "dx_order = ['nv', 'mel', 'bkl', 'bcc', 'akiec', 'vasc', 'df']\n",
            "counts = [df['dx'].value_counts().get(dx, 0) for dx in dx_order]\n",
            "labels = [f\"{dx.upper()}\\n({CLASS_NAMES[dx].split('/')[0].strip()})\" for dx in dx_order]\n",
            "colors = ['#4C72B0', '#C44E52', '#55A868', '#E15759', '#EDC948', '#76B7B2', '#B07AA1']\n",
            "bars = plt.bar(labels, counts, color=colors, edgecolor='black', alpha=0.9)\n",
            "plt.title('HAM10000 Diagnostic Class Frequency (Total = 10,015)', fontsize=13, fontweight='bold')\n",
            "plt.ylabel('Number of Dermatoscopic Images', fontsize=11)\n",
            "plt.grid(axis='y', linestyle='--', alpha=0.7)\n",
            "for bar in bars:\n",
            "    y = bar.get_height()\n",
            "    pct = (y / len(df)) * 100\n",
            "    plt.text(bar.get_x() + bar.get_width()/2, y + 80, f'{y:,}\\n({pct:.1f}%)', ha='center', fontweight='bold', fontsize=9)\n",
            "plt.ylim(0, max(counts) * 1.15)\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 4. Investigation of the Multi-Image Lesion Phenomenon\n",
            "**Data Leakage Warning:** Many physical lesions possess multiple dermatoscopic captures. "
            "Partitioning by image ID will result in catastrophic data leakage between train and test splits."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "images_per_lesion = df['lesion_id'].value_counts()\n",
            "single_img = (images_per_lesion == 1).sum()\n",
            "multi_img = (images_per_lesion > 1).sum()\n",
            "print(f'Unique Lesions with exactly 1 image:  {single_img:,} ({single_img/len(images_per_lesion)*100:.2f}%)')\n",
            "print(f'Unique Lesions with multiple images:  {multi_img:,} ({multi_img/len(images_per_lesion)*100:.2f}%)')\n",
            "print(f'Maximum images associated with 1 lesion: {images_per_lesion.max()}')\n",
            "print('\\nBreakdown of acquisition counts:')\n",
            "print(images_per_lesion.value_counts().sort_index())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 5. Demographic Breakdown & Missing Value Analysis"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('Missing Values per Column:')\n",
            "for col in df.columns:\n",
            "    nulls = int(df[col].isna().sum())\n",
            "    print(f'  {col:<15}: {nulls} missing ({nulls/len(df)*100:.2f}%)')\n",
            "\n",
            "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
            "valid_age = df['age'].dropna().astype(float)\n",
            "axes[0].hist(valid_age, bins=16, color='#4E79A7', edgecolor='black', alpha=0.85)\n",
            "axes[0].set_title('Patient Age Distribution (Median: 50.0 yrs)', fontweight='bold')\n",
            "axes[0].set_xlabel('Age (Years)')\n",
            "axes[0].set_ylabel('Number of Patients')\n",
            "axes[0].axvline(valid_age.median(), color='red', linestyle='--', label='Median: 50')\n",
            "axes[0].legend()\n",
            "\n",
            "sex_counts = df['sex'].fillna('unknown').value_counts()\n",
            "axes[1].bar(sex_counts.index.str.capitalize(), sex_counts.values, color=['#59A14F', '#EDC948', '#BAB0AC'], edgecolor='black')\n",
            "axes[1].set_title('Patient Biological Sex', fontweight='bold')\n",
            "axes[1].set_ylabel('Count')\n",
            "for i, v in enumerate(sex_counts.values):\n",
            "    axes[1].text(i, v + 50, f'{v:,}', ha='center', fontweight='bold')\n",
            "\n",
            "loc_counts = df['localization'].fillna('unknown').value_counts().head(8)\n",
            "axes[2].barh(loc_counts.index.str.capitalize()[::-1], loc_counts.values[::-1], color='#E15759', edgecolor='black')\n",
            "axes[2].set_title('Top 8 Anatomical Localizations', fontweight='bold')\n",
            "axes[2].set_xlabel('Count')\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 6. Verification of Stratified Group Splits (Train: 70%, Val: 15%, Test: 15%)\n",
            "Audit the processed split metadata generated by `scripts/prepare_dataset.py` to prove zero leakage."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "train_df = pd.read_csv(ROOT_DIR / 'data' / 'processed' / 'train_metadata.csv')\n",
            "val_df   = pd.read_csv(ROOT_DIR / 'data' / 'processed' / 'val_metadata.csv')\n",
            "test_df  = pd.read_csv(ROOT_DIR / 'data' / 'processed' / 'test_metadata.csv')\n",
            "\n",
            "print(f'Train Images: {len(train_df):,} ({len(train_df)/len(df)*100:.2f}%)')\n",
            "print(f'Val Images:   {len(val_df):,} ({len(val_df)/len(df)*100:.2f}%)')\n",
            "print(f'Test Images:  {len(test_df):,} ({len(test_df)/len(df)*100:.2f}%)')\n",
            "\n",
            "tr_lesions = set(train_df['lesion_id'])\n",
            "val_lesions = set(val_df['lesion_id'])\n",
            "test_lesions = set(test_df['lesion_id'])\n",
            "\n",
            "print('\\n--- ZERO LEAKAGE AUDIT ---')\n",
            "print('Train lesions ∩ Val lesions:  ', len(tr_lesions & val_lesions))\n",
            "print('Train lesions ∩ Test lesions: ', len(tr_lesions & test_lesions))\n",
            "print('Val lesions ∩ Test lesions:   ', len(val_lesions & test_lesions))\n",
            "\n",
            "assert len(tr_lesions & val_lesions) == 0, 'LEAKAGE ERROR: Train/Val overlap!'\n",
            "assert len(tr_lesions & test_lesions) == 0, 'LEAKAGE ERROR: Train/Test overlap!'\n",
            "assert len(val_lesions & test_lesions) == 0, 'LEAKAGE ERROR: Val/Test overlap!'\n",
            "print('VERIFIED: Perfect statistical isolation across all partitions!')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 7. Class Imbalance Mitigation: Loss Weights\n",
            "Compute inverse-frequency loss weights for training."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "weights_info = compute_class_weights(train_df, method='balanced')\n",
            "print('Calculated Balanced Training Loss Weights:')\n",
            "for dx, w in weights_info['weights_by_dx'].items():\n",
            "    print(f'  {dx:<6} ({CLASS_NAMES[dx]:<45}): weight = {w}')"
        ]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.12.10"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

nb_path = Path("notebooks/01_dataset_exploration.ipynb")
with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Successfully generated {nb_path} with {len(cells)} cells.")
