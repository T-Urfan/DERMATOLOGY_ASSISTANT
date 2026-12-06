"""
Comprehensive Model Evaluation System for Dermatology Assistant.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)

This module provides exhaustive, mathematically rigorous evaluation of the
trained MobileNetV2 skin lesion classification model strictly on the untouched
test partition (data/processed/test_metadata.csv).
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt

# Ensure project root is accessible
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_MAP,
    INDEX_TO_CLASS,
    CLASS_NAMES,
    RISK_MAPPING,
    TEST_METADATA_CSV,
    BEST_MODEL_CHECKPOINT,
    IMAGE_SIZE,
    BATCH_SIZE,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("evaluator")

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ==============================================================================
# 1. PURE NUMPY MATHEMATICAL METRICS (ZERO DEPENDENCY / DETERMINISTIC)
# ==============================================================================

def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 7) -> np.ndarray:
    """
    Compute multi-class confusion matrix C where C[i, j] is the count of observations
    known to be in class i and predicted to be in class j.
    """
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def compute_roc_curve_and_auc(y_true_binary: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    """
    Compute binary Receiver Operating Characteristic (ROC) curve and Area Under Curve (AUC)
    using the trapezoidal rule.
    
    Returns:
        (fpr, tpr, auc, is_valid)
    """
    num_pos = int(np.sum(y_true_binary == 1))
    num_neg = int(np.sum(y_true_binary == 0))
    
    if num_pos == 0 or num_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5, False

    # Check if scores have variance
    if np.all(y_score == y_score[0]):
        # Degenerate case: all probabilities identical
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5, False

    # Sort descending by predicted score
    desc_idx = np.argsort(y_score)[::-1]
    y_true_sorted = y_true_binary[desc_idx]
    y_score_sorted = y_score[desc_idx]

    # Distinct threshold indices
    distinct_mask = np.r_[y_score_sorted[1:] != y_score_sorted[:-1], True]
    threshold_indices = np.where(distinct_mask)[0]

    tps = np.cumsum(y_true_sorted)[threshold_indices]
    fps = (threshold_indices + 1) - tps

    # Add (0, 0) origin
    tpr = np.r_[0.0, tps / num_pos]
    fpr = np.r_[0.0, fps / num_neg]

    # Trapezoidal integration for AUC
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0))
    return fpr, tpr, round(auc, 4), True


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    class_codes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Calculate all rubric-mandated classification metrics:
    - Overall accuracy
    - Balanced accuracy
    - Macro precision, recall, F1
    - Weighted precision, recall, F1
    - Per-class precision, recall, F1, specificity, support
    - Multiclass One-vs-Rest ROC-AUC
    - Confusion Matrix
    """
    if class_codes is None:
        class_codes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    
    num_classes = len(class_codes)
    total_samples = len(y_true)
    
    if total_samples == 0:
        raise ValueError("Empty ground truth array provided for evaluation.")

    # 1. Confusion Matrix
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    
    # 2. Overall Accuracy
    overall_accuracy = float(np.sum(np.diag(cm)) / total_samples)

    # 3. Per-class metrics
    per_class = {}
    precisions = []
    recalls = []
    f1s = []
    supports = []

    for c in range(num_classes):
        code = class_codes[c]
        name = CLASS_NAMES.get(code, code)
        tp = int(cm[c, c])
        fp = int(np.sum(cm[:, c]) - tp)
        fn = int(np.sum(cm[c, :]) - tp)
        tn = int(total_samples - tp - fp - fn)
        support = tp + fn

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float((2 * prec * rec) / (prec + rec)) if (prec + rec) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        # One-vs-Rest ROC-AUC
        y_binary = (y_true == c).astype(int)
        scores_c = y_probs[:, c] if y_probs is not None and y_probs.shape[1] > c else np.zeros(total_samples)
        fpr, tpr, roc_auc, is_valid_auc = compute_roc_curve_and_auc(y_binary, scores_c)

        per_class[code] = {
            "class_index": c,
            "class_code": code,
            "class_name": name,
            "risk_tier": RISK_MAPPING.get(code, {}).get("tier", "Unknown"),
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "specificity": round(spec, 4),
            "roc_auc": roc_auc,
            "roc_auc_valid": is_valid_auc,
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
        }

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)

    supports_arr = np.array(supports, dtype=float)
    weights = supports_arr / np.sum(supports_arr) if np.sum(supports_arr) > 0 else np.ones(num_classes) / num_classes

    # 4. Macro & Weighted Aggregations
    macro_precision = float(np.mean(precisions))
    macro_recall = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))

    weighted_precision = float(np.sum(np.array(precisions) * weights))
    weighted_recall = float(np.sum(np.array(recalls) * weights))
    weighted_f1 = float(np.sum(np.array(f1s) * weights))

    # 5. Balanced Accuracy (unweighted average of recall across classes)
    balanced_accuracy = float(np.mean(recalls))

    # 6. Macro ROC-AUC
    valid_aucs = [v["roc_auc"] for v in per_class.values() if v["roc_auc_valid"]]
    macro_roc_auc = float(np.mean(valid_aucs)) if valid_aucs else 0.5

    # 7. Melanoma Critical Safety Metrics
    mel_metrics = per_class.get("mel", {})
    mel_tp = mel_metrics.get("tp", 0)
    mel_fn = mel_metrics.get("fn", 0)
    mel_fp = mel_metrics.get("fp", 0)
    mel_tn = mel_metrics.get("tn", 0)
    mel_support = mel_metrics.get("support", 0)
    mel_sensitivity = mel_metrics.get("recall", 0.0)
    mel_precision = mel_metrics.get("precision", 0.0)
    mel_miss_rate = float(mel_fn / mel_support) if mel_support > 0 else 0.0

    return {
        "overall_accuracy": round(overall_accuracy, 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_precision": round(weighted_precision, 4),
        "weighted_recall": round(weighted_recall, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_roc_auc": round(macro_roc_auc, 4),
        "total_test_samples": total_samples,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "melanoma_risk_analysis": {
            "class_code": "mel",
            "class_name": "Melanoma",
            "total_actual_melanoma": mel_support,
            "true_positives": mel_tp,
            "false_negatives": mel_fn,
            "false_positives": mel_fp,
            "true_negatives": mel_tn,
            "sensitivity_recall": mel_sensitivity,
            "precision": mel_precision,
            "miss_rate_fnr": round(mel_miss_rate, 4),
            "safety_verdict": (
                "CRITICAL WARNING: The model has non-zero false negatives for melanoma. "
                "In clinical dermatology, a false negative is potentially life-threatening. "
                "This classifier MUST NEVER be utilized for independent clinical triage or diagnostic clearance."
            ),
        },
    }


# ==============================================================================
# 2. MODEL EVALUATION EXECUTION
# ==============================================================================

def run_model_inference_on_test_set(
    checkpoint_path: Optional[Path] = None,
    test_csv_path: Optional[Path] = None,
    batch_size: int = BATCH_SIZE,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Run PyTorch evaluation loop on the test set.
    
    Returns:
        (y_true, y_pred, y_probs, test_df)
    """
    from src.model import build_model
    from src.dataset import HAM10000Dataset

    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for model inference.")

    if checkpoint_path is None:
        checkpoint_path = BEST_MODEL_CHECKPOINT
    if test_csv_path is None:
        test_csv_path = TEST_METADATA_CSV

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    if not test_csv_path.exists():
        raise FileNotFoundError(f"Test metadata CSV not found: {test_csv_path}")

    # Set compute device
    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    logger.info(f"Loading trained model from {checkpoint_path} onto {dev}...")
    model = build_model(pretrained=False, freeze_backbone=False)
    try:
        ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location=dev)
    
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
    else:
        model.load_state_dict(ckpt)

    model.to(dev)
    model.eval()

    logger.info(f"Loading test partition from {test_csv_path}...")
    test_df = pd.read_csv(test_csv_path)
    test_ds = HAM10000Dataset(test_df, is_training=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    all_targets = []
    all_preds = []
    all_probs = []

    logger.info(f"Evaluating {len(test_df)} test samples across {len(test_loader)} batches...")
    with torch.no_grad():
        for batch_idx, (images, targets, meta) in enumerate(test_loader):
            images = images.to(dev)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)

            all_targets.extend(targets.numpy())
            all_preds.extend(preds)
            all_probs.append(probs)

    y_true = np.array(all_targets, dtype=int)
    y_pred = np.array(all_preds, dtype=int)
    y_probs = np.vstack(all_probs)

    logger.info("Evaluation inference completed successfully.")
    return y_true, y_pred, y_probs, test_df


# ==============================================================================
# 3. VISUALIZATION GENERATORS
# ==============================================================================

def generate_confusion_matrix_plot(cm: np.ndarray, class_codes: List[str], output_path: Path) -> None:
    """
    Generate professional confusion matrix heatmap with cell counts and percentages.
    """
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Sample Count", rotation=-90, va="bottom", fontsize=11, fontweight="bold")

    class_labels = [c.upper() for c in class_codes]
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_labels,
        yticklabels=class_labels,
        title="Dermatology Assistant: 7-Class Confusion Matrix (Test Set)",
        ylabel="Actual Ground Truth Class",
        xlabel="Model Predicted Class",
    )
    ax.title.set_fontsize(14)
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(12)
    ax.yaxis.label.set_fontsize(12)

    # Threshold for text color contrast
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        row_sum = np.sum(cm[i, :])
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = (val / row_sum * 100) if row_sum > 0 else 0.0
            text_color = "white" if val > thresh else "black"
            ax.text(
                j, i, f"{val}\n({pct:.1f}%)",
                ha="center", va="center",
                color=text_color, fontsize=10, fontweight="bold"
            )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved confusion matrix plot: {output_path}")


def generate_training_curves_plot(history_csv_path: Path, output_path: Path) -> None:
    """
    Plot 3-panel training curves: Loss, Accuracy, and Macro F1 over epochs.
    """
    if not history_csv_path.exists():
        logger.warning(f"Training history CSV not found at {history_csv_path}; skipping training curves plot.")
        return

    hist = pd.read_csv(history_csv_path)
    epochs = hist["epoch"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Loss Curve
    axes[0].plot(epochs, hist["train_loss"], "b-o", linewidth=2, label="Train Loss")
    axes[0].plot(epochs, hist["val_loss"], "r--s", linewidth=2, label="Val Loss")
    axes[0].set_title("Cross-Entropy Loss vs. Epochs", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Weighted Cross-Entropy Loss", fontsize=11)
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend(fontsize=10)

    # 2. Accuracy Curve
    axes[1].plot(epochs, hist["train_acc"] * 100, "b-o", linewidth=2, label="Train Accuracy")
    axes[1].plot(epochs, hist["val_acc"] * 100, "r--s", linewidth=2, label="Val Accuracy")
    axes[1].set_title("Top-1 Accuracy (%) vs. Epochs", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Accuracy (%)", fontsize=11)
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend(fontsize=10)

    # 3. Macro F1 Curve
    axes[2].plot(epochs, hist["train_macro_f1"], "g-o", linewidth=2, label="Train Macro F1")
    axes[2].plot(epochs, hist["val_macro_f1"], "m--^", linewidth=2, label="Val Macro F1 (Checkpoint Metric)")
    axes[2].set_title("Macro F1-Score vs. Epochs", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Epoch", fontsize=11)
    axes[2].set_ylabel("Macro F1-Score", fontsize=11)
    axes[2].grid(True, linestyle="--", alpha=0.6)
    axes[2].legend(fontsize=10)

    fig.suptitle("MobileNetV2 Transfer Learning Convergence Curves", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved training curves plot: {output_path}")


def generate_roc_curves_plot(metrics: Dict[str, Any], output_path: Path) -> None:
    """
    Plot Multiclass One-vs-Rest ROC curves with AUC annotations.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    per_class = metrics["per_class"]
    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#ffff33", "#a65628"]

    for idx, (code, data) in enumerate(per_class.items()):
        fpr = np.array(data["fpr"])
        tpr = np.array(data["tpr"])
        auc_val = data["roc_auc"]
        name = CLASS_NAMES.get(code, code)
        color = colors[idx % len(colors)]
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{code.upper()} ({name[:20]}...) - AUC = {auc_val:.3f}")

    # Chance line
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, alpha=0.7, label="Chance Level (AUC = 0.500)")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Multiclass One-vs-Rest ROC Curves (Macro AUC = {metrics['macro_roc_auc']:.3f})",
        fontsize=14, fontweight="bold"
    )
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="lower right", fontsize=10, frameon=True)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved ROC curves plot: {output_path}")


def generate_per_class_metrics_plot(metrics: Dict[str, Any], output_path: Path) -> None:
    """
    Generate grouped bar chart comparing Precision, Recall, and F1 across 7 classes.
    """
    per_class = metrics["per_class"]
    codes = list(per_class.keys())
    labels = [c.upper() for c in codes]
    
    precisions = [per_class[c]["precision"] * 100 for c in codes]
    recalls = [per_class[c]["recall"] * 100 for c in codes]
    f1s = [per_class[c]["f1_score"] * 100 for c in codes]

    x = np.arange(len(codes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    rects1 = ax.bar(x - width, precisions, width, label="Precision", color="#3498db")
    rects2 = ax.bar(x, recalls, width, label="Recall (Sensitivity)", color="#2ecc71")
    rects3 = ax.bar(x + width, f1s, width, label="F1-Score", color="#e74c3c")

    ax.set_ylabel("Score (%)", fontsize=12, fontweight="bold")
    ax.set_title("Per-Class Precision, Recall, and F1-Score Comparison (Test Set)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontweight="bold")
    ax.set_ylim([0, 105])
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)
    ax.legend(fontsize=11)

    # Annotate bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                ax.annotate(
                    f"{height:.1f}%",
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, fontweight="bold"
                )
    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved per-class comparison plot: {output_path}")


def generate_class_distribution_plot(metrics: Dict[str, Any], output_path: Path) -> None:
    """
    Generate horizontal bar chart of test set class support and imbalance ratio.
    """
    per_class = metrics["per_class"]
    codes = list(per_class.keys())
    names = [f"{c.upper()} ({CLASS_NAMES.get(c, c)[:22]})" for c in codes]
    supports = [per_class[c]["support"] for c in codes]
    total = sum(supports)
    percentages = [(s / total) * 100 for s in supports]

    # Sort descending
    sort_idx = np.argsort(supports)
    names_sorted = [names[i] for i in sort_idx]
    supports_sorted = [supports[i] for i in sort_idx]
    percentages_sorted = [percentages[i] for i in sort_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names_sorted, supports_sorted, color="#34495e", edgecolor="#2c3e50")

    ax.set_xlabel("Number of Test Samples", fontsize=12, fontweight="bold")
    ax.set_title(f"Test Partition Class Distribution (Total N = {total:,})", fontsize=14, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.6)

    for bar, pct in zip(bars, percentages_sorted):
        width = bar.get_width()
        ax.text(
            width + (max(supports_sorted) * 0.01),
            bar.get_y() + bar.get_height() / 2,
            f"{int(width):,} ({pct:.1f}%)",
            va="center", ha="left", fontsize=9, fontweight="bold"
        )

    ax.set_xlim([0, max(supports_sorted) * 1.15])
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved class distribution plot: {output_path}")


# ==============================================================================
# 4. EXPORT & ARTIFACT GENERATION
# ==============================================================================

def export_classification_report_csv(metrics: Dict[str, Any], output_path: Path) -> pd.DataFrame:
    """
    Export classification report table as a clean CSV file.
    """
    rows = []
    for code, data in metrics["per_class"].items():
        rows.append({
            "class_code": code,
            "class_name": data["class_name"],
            "risk_tier": data["risk_tier"],
            "support": data["support"],
            "true_positives": data["tp"],
            "false_positives": data["fp"],
            "false_negatives": data["fn"],
            "true_negatives": data["tn"],
            "precision": data["precision"],
            "recall_sensitivity": data["recall"],
            "specificity": data["specificity"],
            "f1_score": data["f1_score"],
            "roc_auc": data["roc_auc"],
        })

    # Summary rows
    rows.append({
        "class_code": "MACRO_AVG",
        "class_name": "Macro Average (Unweighted)",
        "risk_tier": "-",
        "support": metrics["total_test_samples"],
        "true_positives": sum(r["true_positives"] for r in rows if r["class_code"] != "MACRO_AVG"),
        "false_positives": sum(r["false_positives"] for r in rows if r["class_code"] != "MACRO_AVG"),
        "false_negatives": sum(r["false_negatives"] for r in rows if r["class_code"] != "MACRO_AVG"),
        "true_negatives": "-",
        "precision": metrics["macro_precision"],
        "recall_sensitivity": metrics["macro_recall"],
        "specificity": "-",
        "f1_score": metrics["macro_f1"],
        "roc_auc": metrics["macro_roc_auc"],
    })
    rows.append({
        "class_code": "WEIGHTED_AVG",
        "class_name": "Weighted Average (Support-Weighted)",
        "risk_tier": "-",
        "support": metrics["total_test_samples"],
        "true_positives": "-",
        "false_positives": "-",
        "false_negatives": "-",
        "true_negatives": "-",
        "precision": metrics["weighted_precision"],
        "recall_sensitivity": metrics["weighted_recall"],
        "specificity": "-",
        "f1_score": metrics["weighted_f1"],
        "roc_auc": "-",
    })

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved classification report CSV: {output_path}")
    return df


def extract_sample_predictions(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    max_samples: int = 5,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Extract concrete correctly classified and misclassified examples for qualitative error analysis.
    """
    correct_examples = []
    incorrect_examples = []

    for i in range(len(y_true)):
        t = y_true[i]
        p = y_pred[i]
        row = test_df.iloc[i]
        
        entry = {
            "index": i,
            "image_id": row.get("image_id", f"SAMPLE_{i}"),
            "lesion_id": row.get("lesion_id", "UNKNOWN"),
            "true_code": INDEX_TO_CLASS[t],
            "true_name": CLASS_NAMES[INDEX_TO_CLASS[t]],
            "predicted_code": INDEX_TO_CLASS[p],
            "predicted_name": CLASS_NAMES[INDEX_TO_CLASS[p]],
            "confidence": float(y_probs[i, p]),
            "confidence_pct": round(float(y_probs[i, p]) * 100, 2),
            "age": row.get("age", "N/A"),
            "sex": row.get("sex", "N/A"),
            "localization": row.get("localization", "N/A"),
        }

        if t == p and len(correct_examples) < max_samples:
            correct_examples.append(entry)
        elif t != p and len(incorrect_examples) < max_samples:
            incorrect_examples.append(entry)

        if len(correct_examples) >= max_samples and len(incorrect_examples) >= max_samples:
            break

    return correct_examples, incorrect_examples
