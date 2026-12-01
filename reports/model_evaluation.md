# Comprehensive Model Evaluation Report
**AI2002 – Artificial Intelligence | Fall 2026 Semester Project**  
**Project Title:** Dermatology Assistant: Skin Lesion Classification and Risk Assessment System  
**Authors:** Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)  
**Architecture:** Pretrained MobileNetV2 (Two-Stage Transfer Learning on Real HAM10000 Images)

---

## 1. Global Test Partition Metrics (N = 2,014)

| Metric | Value |
|---|---|
| **Overall Accuracy** | **81.88%** |
| **Balanced Accuracy** | **65.56%** |
| **Macro Precision** | **65.26%** |
| **Macro Recall (Sensitivity)** | **65.56%** |
| **Macro F1-Score** | **64.55%** |
| **Weighted F1-Score** | **81.72%** |
| **Macro ROC-AUC (OvR)** | **0.9469** |

---

## 2. Melanoma Clinical Risk Analysis

- **Total Actual Melanoma Cases:** 222
- **True Positives (TP):** 122
- **False Negatives (FN):** 100
- **Standard Argmax Sensitivity (Recall):** 54.95%
- **High-Risk Screening Sensitivity (P(mel) >= 0.30):** 61.71% (137/222 flagged)
- **Safety Notice:** ACADEMIC PROTOTYPE ONLY: Despite improved benchmark recall, non-zero melanoma false negatives remain. Must NOT be used for autonomous clinical diagnosis without licensed dermatologist review.
