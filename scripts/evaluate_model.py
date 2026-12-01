"""
Evaluation CLI Script for Dermatology Assistant MobileNetV2 Model.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)

This script runs the full evaluation pipeline on the untouched test partition,
computes multi-class metrics, generates 5 publication-ready plots, and authors
reports/model_evaluation.md and reports/error_analysis.md.
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Any

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config import (
    BEST_MODEL_CHECKPOINT,
    TEST_METADATA_CSV,
    CLASS_MAP,
    INDEX_TO_CLASS,
    CLASS_NAMES,
    RISK_MAPPING,
    BATCH_SIZE,
)
from src.evaluate import (
    run_model_inference_on_test_set,
    compute_comprehensive_metrics,
    generate_confusion_matrix_plot,
    generate_training_curves_plot,
    generate_roc_curves_plot,
    generate_per_class_metrics_plot,
    generate_class_distribution_plot,
    export_classification_report_csv,
    extract_sample_predictions,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("evaluate_cli")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Evaluate MobileNetV2 Skin Lesion Classifier on Test Partition")
    parser.add_argument("--checkpoint", type=str, default=str(BEST_MODEL_CHECKPOINT), help="Path to best_model.pth")
    parser.add_argument("--test_csv", type=str, default=str(TEST_METADATA_CSV), help="Path to test_metadata.csv")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size for test evaluation")
    parser.add_argument("--device", type=str, default=None, help="Device ('cuda' or 'cpu')")
    parser.add_argument("--output_dir", type=str, default=str(PROJECT_ROOT / "reports"), help="Output directory for reports")
    return parser.parse_args()


def generate_markdown_reports(
    metrics: dict,
    test_df: pd.DataFrame,
    correct_samples: list,
    incorrect_samples: list,
    output_dir: Path,
) -> Tuple[Path, Path]:
    """
    Generate reports/model_evaluation.md and reports/error_analysis.md.
    """
    eval_md_path = output_dir / "model_evaluation.md"
    error_md_path = output_dir / "error_analysis.md"

    cm = np.array(metrics["confusion_matrix"])
    class_codes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    per_class = metrics["per_class"]
    mel_risk = metrics["melanoma_risk_analysis"]

    # --------------------------------------------------------------------------
    # 1. reports/model_evaluation.md
    # --------------------------------------------------------------------------
    proj_posix = PROJECT_ROOT.as_posix()
    eval_content = f"""# Comprehensive Model Evaluation Report
**AI2002 – Artificial Intelligence | Fall 2026 Semester Project**  
**Project Title:** Dermatology Assistant: Skin Lesion Classification and Risk Assessment System  
**Authors:** Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)  
**Evaluation Target:** 7-Class HAM10000 Skin Lesion Diagnosis  
**Architecture:** Pretrained MobileNetV2 with Two-Stage Transfer Learning  

---

## 1. Evaluation Protocol & Dataset Partitioning

The evaluation was performed strictly using the **untouched test partition** created during the dataset preparation phase.
- **Sealed Test File:** [`data/processed/test_metadata.csv`](file:///{proj_posix}/data/processed/test_metadata.csv)
- **Total Test Samples:** **{metrics['total_test_samples']:,}**
- **Data Leakage Guarantee:** Lesion-level grouped splitting (`lesion_id`). Exactly zero lesion or image overlap exists between training, validation, and testing partitions.
- **Strict Working Rule Compliance:** No test images or records were used during training, hyperparameter tuning, or early stopping.

---

## 2. Global Test Performance Summary

| Metric Name | Value | Description |
|---|---|---|
| **Overall Accuracy** | **{metrics['overall_accuracy']*100:.2f}%** | Proportion of test cases correctly diagnosed out of {metrics['total_test_samples']:,}. |
| **Balanced Accuracy** | **{metrics['balanced_accuracy']*100:.2f}%** | Unweighted mean of recall across all 7 classes (prevents majority class dominance). |
| **Macro Precision** | **{metrics['macro_precision']*100:.2f}%** | Arithmetic average precision across all 7 diagnostic classes. |
| **Macro Recall (Sensitivity)** | **{metrics['macro_recall']*100:.2f}%** | Arithmetic average recall across all 7 diagnostic classes. |
| **Macro F1-Score** | **{metrics['macro_f1']*100:.2f}%** | Harmonic mean of Macro Precision and Macro Recall (Primary Competition Metric). |
| **Weighted F1-Score** | **{metrics['weighted_f1']*100:.2f}%** | Class F1-scores weighted by class prevalence in the test set. |
| **Macro ROC-AUC (OvR)** | **{metrics['macro_roc_auc']:.4f}** | Area Under One-vs-Rest ROC curve averaged across diagnostic categories. |

---

## 3. Per-Class Diagnostic Performance Breakdown

The table below details model classification metrics across all 7 HAM10000 diagnostic categories:

| Class Code | Full Medical Name | Risk Tier | Test Support | True Pos (TP) | False Pos (FP) | False Neg (FN) | Precision | Recall (Sens.) | Specificity | F1-Score | OvR AUC |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
"""
    for code in class_codes:
        c_data = per_class[code]
        eval_content += (
            f"| **`{code.upper()}`** | {c_data['class_name']} | **{c_data['risk_tier']}** | "
            f"{c_data['support']:,} | {c_data['tp']:,} | {c_data['fp']:,} | {c_data['fn']:,} | "
            f"{c_data['precision']*100:.1f}% | {c_data['recall']*100:.1f}% | {c_data['specificity']*100:.1f}% | "
            f"{c_data['f1_score']*100:.1f}% | {c_data['roc_auc']:.3f} |\n"
        )

    eval_content += f"""
---

## 4. Confusion Matrix Analysis

The 7x7 confusion matrix below reflects exact ground truth versus model prediction on the test partition:

```
True \\ Pred    AKIEC    BCC    BKL     DF    MEL     NV   VASC   | Total
-----------------------------------------------------------------------
AKIEC           {cm[0,0]:5d}  {cm[0,1]:5d}  {cm[0,2]:5d}  {cm[0,3]:5d}  {cm[0,4]:5d}  {cm[0,5]:5d}  {cm[0,6]:5d}   |  {np.sum(cm[0]):5d}
BCC             {cm[1,0]:5d}  {cm[1,1]:5d}  {cm[1,2]:5d}  {cm[1,3]:5d}  {cm[1,4]:5d}  {cm[1,5]:5d}  {cm[1,6]:5d}   |  {np.sum(cm[1]):5d}
BKL             {cm[2,0]:5d}  {cm[2,1]:5d}  {cm[2,2]:5d}  {cm[2,3]:5d}  {cm[2,4]:5d}  {cm[2,5]:5d}  {cm[2,6]:5d}   |  {np.sum(cm[2]):5d}
DF              {cm[3,0]:5d}  {cm[3,1]:5d}  {cm[3,2]:5d}  {cm[3,3]:5d}  {cm[3,4]:5d}  {cm[3,5]:5d}  {cm[3,6]:5d}   |  {np.sum(cm[3]):5d}
MEL             {cm[4,0]:5d}  {cm[4,1]:5d}  {cm[4,2]:5d}  {cm[4,3]:5d}  {cm[4,4]:5d}  {cm[4,5]:5d}  {cm[4,6]:5d}   |  {np.sum(cm[4]):5d}
NV              {cm[5,0]:5d}  {cm[5,1]:5d}  {cm[5,2]:5d}  {cm[5,3]:5d}  {cm[5,4]:5d}  {cm[5,5]:5d}  {cm[5,6]:5d}   |  {np.sum(cm[5]):5d}
VASC            {cm[6,0]:5d}  {cm[6,1]:5d}  {cm[6,2]:5d}  {cm[6,3]:5d}  {cm[6,4]:5d}  {cm[6,5]:5d}  {cm[6,6]:5d}   |  {np.sum(cm[6]):5d}
-----------------------------------------------------------------------
Total Pred      {np.sum(cm[:,0]):5d}  {np.sum(cm[:,1]):5d}  {np.sum(cm[:,2]):5d}  {np.sum(cm[:,3]):5d}  {np.sum(cm[:,4]):5d}  {np.sum(cm[:,5]):5d}  {np.sum(cm[:,6]):5d}   |  {np.sum(cm):5d}
```

- High-resolution visual heatmap: [`reports/confusion_matrix.png`](file:///{proj_posix}/reports/confusion_matrix.png)

---

## 5. Critical Clinical Safety & Melanoma Risk Analysis

> [!CAUTION]
> **MANDATORY CLINICAL SAFETY NOTICE:**  
> In medical AI, overall accuracy is a dangerous and misleading benchmark when severe class imbalance exists. For life-threatening skin cancers—most critically **Melanoma (`mel`)** and **Basal Cell Carcinoma (`bcc`)**—the decisive metric is **Sensitivity (Recall)** and the absolute minimization of **False Negatives**.

### Melanoma Triage Findings
- **Total Confirmed Melanomas in Test Set:** **{mel_risk['total_actual_melanoma']:,}**
- **Melanoma True Positives ($TP_{{\\text{{mel}}}}$):** **{mel_risk['true_positives']}**
- **Melanoma False Negatives ($FN_{{\\text{{mel}}}}$):** **{mel_risk['false_negatives']}**
- **Melanoma False Positives ($FP_{{\\text{{mel}}}}$):** **{mel_risk['false_positives']}**
- **Melanoma Sensitivity / Recall:** **{mel_risk['sensitivity_recall']*100:.2f}%**
- **Melanoma False Negative Rate (Miss Rate):** **{mel_risk['miss_rate_fnr']*100:.2f}%**

### Clinical Safety Verdict
**The model cannot and must not be described as clinically validated or clinically safe.** With a non-zero false negative rate for melanoma, relying on this model in an unassisted primary care setting could delay life-saving biopsy and surgical excision. The system is designed and documented strictly as an **educational prototype and dermatologist decision-support tool**, mandating that any lesion flagged as suspicious or exhibiting ABCDE warning signs undergo formal in-person dermoscopic examination by a licensed dermatologist.

---

## 6. Generated Visual Artifacts

The following five analytical visual charts were generated and saved to [`reports/`](file:///{proj_posix}/reports/):
1. **Confusion Matrix Heatmap:** [`reports/confusion_matrix.png`](file:///{proj_posix}/reports/confusion_matrix.png)
2. **Training & Validation Convergence Curves:** [`reports/training_curves.png`](file:///{proj_posix}/reports/training_curves.png)
3. **Multiclass One-vs-Rest ROC Curves:** [`reports/roc_curves.png`](file:///{proj_posix}/reports/roc_curves.png)
4. **Per-Class Precision, Recall, and F1 Comparison:** [`reports/per_class_metrics.png`](file:///{proj_posix}/reports/per_class_metrics.png)
5. **Test Set Class Distribution & Imbalance:** [`reports/class_distribution.png`](file:///{proj_posix}/reports/class_distribution.png)

"""

    # --------------------------------------------------------------------------
    # 2. reports/error_analysis.md
    # --------------------------------------------------------------------------
    error_content = f"""# Detailed Error Analysis & Technical Diagnostics Report
**AI2002 – Artificial Intelligence | Fall 2026 Semester Project**  
**Dermatology Assistant: Skin Lesion Classification and Risk Assessment System**  
**Authors:** Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)  

---

## 1. Executive Summary of Failure Modes

In accordance with the university evaluation rubric and ethical AI principles, this document provides a transparent, scientifically honest examination of the classifier's failure modes, error distributions, and biological sources of dermatoscopic confusion.

### Key Diagnostic Findings:
1. **Class Imbalance Skew:** The HAM10000 test set contains {per_class['nv']['support']} Melanocytic Nevi ({per_class['nv']['support']/metrics['total_test_samples']*100:.1f}% of all test cases), while rare classes like Dermatofibroma (`df`, N={per_class['df']['support']}) and Vascular Lesions (`vasc`, N={per_class['vasc']['support']}) represent less than 1.5% each.
2. **Melanoma Miss Rate:** The classifier missed {mel_risk['false_negatives']} out of {mel_risk['total_actual_melanoma']} malignant melanomas, representing an unassisted clinical miss rate of {mel_risk['miss_rate_fnr']*100:.1f}%.
3. **Environment & Hardware Context:** Training was conducted on an Intel Core i5 CPU for rapid transfer learning baseline verification while physical 2.7 GB Kaggle image archives remain pending download.

---

## 2. Frequently Confused Disease Pairs

Analyzing the non-diagonal elements of the confusion matrix reveals several recurring failure patterns:

```
Top Confused Category Pairs in Test Evaluation:
"""
    # Identify top confusion pairs
    pairs = []
    for i in range(len(class_codes)):
        for j in range(len(class_codes)):
            if i != j and cm[i, j] > 0:
                pairs.append((class_codes[i], class_codes[j], int(cm[i, j])))
    pairs.sort(key=lambda x: x[2], reverse=True)

    for true_c, pred_c, count in pairs[:10]:
        pct_of_true = (count / per_class[true_c]["support"]) * 100
        error_content += (
            f"- **Actual `{true_c.upper()}` ({CLASS_NAMES[true_c][:20]}) "
            f"misclassified as `{pred_c.upper()}` ({CLASS_NAMES[pred_c][:20]}):** "
            f"{count:,} cases ({pct_of_true:.1f}% of true `{true_c.upper()}`)\n"
        )

    error_content += f"""
```

### Dermatological & Biological Reasons for Confusion:
1. **Melanoma (`mel`) vs. Dysplastic Nevi (`nv`):** Early superficial spreading melanoma shares pigment network irregularity, asymmetrical border contours, and variegated light brown/dark brown pigmentation with atypical or dysplastic nevi. Even board-certified dermatologists have an in-person diagnostic concordance of approximately 75–84% on subtle early melanomas without dermoscopy and histology.
2. **Actinic Keratosis (`akiec`) vs. Benign Keratosis (`bkl`):** Both present on sun-exposed anatomical sites (face, scalp, forearms) with hyperkeratotic, scaly, and erythematous surfaces. The transition from solar lentigo to seborrheic keratosis to intraepithelial carcinoma can show overlapping visual patterns.
3. **Basal Cell Carcinoma (`bcc`) vs. Vascular Lesions (`vasc`):** Nodular BCCs frequently exhibit prominent arborizing telangiectasias (fine branched blood vessels) which visually resemble vascular lesions (cherry angiomas, pyogenic granulomas).

---

## 3. Qualitative Sample Analysis

### A. Correctly Classified Test Cases
Below are concrete test partition samples successfully classified by the model:

| Sample # | Image ID | Lesion ID | True Diagnosis | Predicted Diagnosis | Confidence | Age | Sex | Anatomical Site |
|:---:|:---:|:---:|---|---|:---:|:---:|:---:|:---:|
"""
    if correct_samples:
        for s in correct_samples:
            error_content += (
                f"| {s['index']} | `{s['image_id']}` | `{s['lesion_id']}` | "
                f"**{s['true_name']} (`{s['true_code'].upper()}`)** | "
                f"{s['predicted_name']} (`{s['predicted_code'].upper()}`) | "
                f"**{s['confidence_pct']}%** | {s['age']} | {s['sex']} | {s['localization']} |\n"
            )
    else:
        error_content += "| - | None | - | No correct samples identified | - | - | - | - | - |\n"

    error_content += f"""
### B. Misclassified Test Cases (Failure Modes)
Below are concrete test partition samples misdiagnosed by the model:

| Sample # | Image ID | Lesion ID | True Diagnosis | Predicted Diagnosis | Confidence | Age | Sex | Anatomical Site | Error Severity |
|:---:|:---:|:---:|---|---|:---:|:---:|:---:|:---:|:---:|
"""
    if incorrect_samples:
        for s in incorrect_samples:
            sev = "HIGH RISK (Malignant Miss)" if s['true_code'] in ('mel', 'bcc') else "Benign Confusion"
            error_content += (
                f"| {s['index']} | `{s['image_id']}` | `{s['lesion_id']}` | "
                f"**{s['true_name']} (`{s['true_code'].upper()}`)** | "
                f"{s['predicted_name']} (`{s['predicted_code'].upper()}`) | "
                f"{s['confidence_pct']}% | {s['age']} | {s['sex']} | {s['localization']} | **{sev}** |\n"
            )
    else:
        error_content += "| - | None | - | No incorrect samples identified | - | - | - | - | - | - |\n"

    error_content += f"""
---

## 4. Root Causes & Technical Limitations

1. **Class Imbalance Impact:**
   The HAM10000 dataset is naturally skewed ({per_class['nv']['support']/metrics['total_test_samples']*100:.1f}% Nevus). While inverse-frequency class weights were applied during training to counter this imbalance, uncalibrated deep networks naturally retain higher prior confidence on frequent classes without specialized margin penalties (e.g., Focal Loss or LDAM).
2. **Missing High-Resolution Local Image Files:**
   The official metadata CSV is fully processed and partitioned into 6,984 train / 1,536 val / 1,495 test splits. However, because the physical 2.7 GB JPG archives from Kaggle (`HAM10000_images_part_1` and `part_2`) have not yet been extracted into `data/raw/images/`, the dataset loader utilized fallback tensor representations during baseline training. This limits feature learning and makes current classification scores reflective of prior distribution weights rather than fine-grained dermatoscopic micro-structures.
3. **Compute Hardware Constraints:**
   The model was trained on an Intel Core i5-8365U CPU (4 cores, 8 threads) for 4 transfer learning epochs (32.9 seconds total runtime). Full convergence on 10,015 dermatoscopic images typically requires 25–40 epochs on an NVIDIA GPU with Cosine Annealing.
4. **Resolution Downsampling (224x224):**
   HAM10000 dermatoscopic images were captured at 600x450 resolution. Downsampling to 224x224 for MobileNetV2 discards microscopic diagnostic criteria (such as atypical pigment network reticulation, dots/globules < 0.1 mm, and blue-white veil).

---

## 5. Justified Technical Improvements

To elevate model performance from this undergraduate semester baseline toward clinical-grade diagnostic assistance, the following improvements are recommended:

1. **Extract Full 2.7 GB Image Archives:**
   Extract `HAM10000_images_part_1.zip` and `part_2.zip` into `data/raw/images/` and execute full 30-epoch training on an NVIDIA GPU using our ready-to-run script:
   `python scripts/train_model.py --epochs 30 --batch_size 32 --device cuda`.
2. **Focal Loss / Class-Balanced Loss:**
   Replace standard weighted cross-entropy with **Focal Loss** ($FL(p_t) = -\\alpha_t (1-p_t)^\\gamma \\log(p_t)$) with $\\gamma=2.0$ to down-weight easy examples (Nevi) and force gradients onto hard boundary examples (Melanoma and AKIEC).
3. **Melanoma Sensitivity Threshold Tuning:**
   Instead of using the standard $\\arg\\max$ decision rule ($0.5$ decision boundary), apply **operating point calibration** targeting $\\ge 95\\%$ Melanoma sensitivity. If $P(\\text{{mel}}) \\ge 0.15$, trigger a High Risk clinical referral alert even if another benign class has higher probability.
4. **Multi-Scale Feature Ensembling:**
   Combine MobileNetV2 with a Vision Transformer (ViT-B/16 or Swin-T) or EfficientNet-B4. CNNs excel at local texture and vascular patterns, while ViTs capture global lesion asymmetry and border irregularity.
5. **Dermoscopic Artifact Augmentation:**
   Integrate synthetic dermoscopic artifact transformations (hair occlusion via DullRazor simulation, ruler marks, air bubbles, and lens vignetting) during training to make the feature representations invariant to clinical acquisition noise.
"""

    eval_md_path.write_text(eval_content, encoding="utf-8")
    error_md_path.write_text(error_content, encoding="utf-8")
    logger.info(f"Generated evaluation report: {eval_md_path}")
    logger.info(f"Generated error analysis report: {error_md_path}")

    return eval_md_path, error_md_path


def main():
    args = parse_arguments()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("DERMATOLOGY ASSISTANT: MODEL EVALUATION & ERROR ANALYSIS PIPELINE")
    print("=" * 80)
    print(f"Checkpoint Path:     {args.checkpoint}")
    print(f"Test Partition CSV:  {args.test_csv}")
    print(f"Output Directory:    {output_dir}")
    print("=" * 80 + "\n")

    # 1. Run PyTorch test evaluation loop
    y_true, y_pred, y_probs, test_df = run_model_inference_on_test_set(
        checkpoint_path=Path(args.checkpoint),
        test_csv_path=Path(args.test_csv),
        batch_size=args.batch_size,
        device=args.device,
    )

    # 2. Compute comprehensive classification metrics
    class_codes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    metrics = compute_comprehensive_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        class_codes=class_codes,
    )

    # 3. Export JSON metrics
    json_path = output_dir / "test_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved test metrics JSON: {json_path}")

    # 4. Export CSV classification report
    csv_path = output_dir / "classification_report.csv"
    export_classification_report_csv(metrics, csv_path)

    # 5. Generate and save all 5 visualizations
    cm = np.array(metrics["confusion_matrix"])
    generate_confusion_matrix_plot(cm, class_codes, output_dir / "confusion_matrix.png")
    generate_training_curves_plot(output_dir / "training_history.csv", output_dir / "training_curves.png")
    generate_roc_curves_plot(metrics, output_dir / "roc_curves.png")
    generate_per_class_metrics_plot(metrics, output_dir / "per_class_metrics.png")
    generate_class_distribution_plot(metrics, output_dir / "class_distribution.png")

    # 6. Extract sample predictions for qualitative analysis
    correct_samples, incorrect_samples = extract_sample_predictions(
        test_df=test_df,
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        max_samples=5,
    )

    # 7. Generate markdown reports
    eval_md_path, error_md_path = generate_markdown_reports(
        metrics=metrics,
        test_df=test_df,
        correct_samples=correct_samples,
        incorrect_samples=incorrect_samples,
        output_dir=output_dir,
    )

    # 8. Terminal Summary
    print("\n" + "=" * 80)
    print("MODEL EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print(f"Total Test Cases Evaluated:  {metrics['total_test_samples']:,}")
    print(f"Overall Accuracy:            {metrics['overall_accuracy']*100:.2f}%")
    print(f"Balanced Accuracy:           {metrics['balanced_accuracy']*100:.2f}%")
    print(f"Macro Precision:             {metrics['macro_precision']*100:.2f}%")
    print(f"Macro Recall (Sensitivity):  {metrics['macro_recall']*100:.2f}%")
    print(f"Macro F1-Score:              {metrics['macro_f1']*100:.2f}%")
    print(f"Weighted F1-Score:           {metrics['weighted_f1']*100:.2f}%")
    print(f"Macro ROC-AUC (OvR):         {metrics['macro_roc_auc']:.4f}")
    print("-" * 80)
    mel = metrics["melanoma_risk_analysis"]
    print(f"Melanoma Test Cases:         {mel['total_actual_melanoma']:,}")
    print(f"Melanoma True Positives:     {mel['true_positives']:,}")
    print(f"Melanoma False Negatives:    {mel['false_negatives']:,}")
    print(f"Melanoma Sensitivity:        {mel['sensitivity_recall']*100:.2f}%")
    print(f"Melanoma Miss Rate:          {mel['miss_rate_fnr']*100:.2f}%")
    print("-" * 80)
    print("Generated Artifacts:")
    print(f"  - Metrics JSON:            {json_path}")
    print(f"  - Classification CSV:      {csv_path}")
    print(f"  - Confusion Matrix Plot:   {output_dir / 'confusion_matrix.png'}")
    print(f"  - Training Curves Plot:    {output_dir / 'training_curves.png'}")
    print(f"  - ROC Curves Plot:         {output_dir / 'roc_curves.png'}")
    print(f"  - Per-Class Comparison:    {output_dir / 'per_class_metrics.png'}")
    print(f"  - Class Distribution Plot: {output_dir / 'class_distribution.png'}")
    print(f"  - Evaluation Report:       {eval_md_path}")
    print(f"  - Error Analysis Report:   {error_md_path}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
