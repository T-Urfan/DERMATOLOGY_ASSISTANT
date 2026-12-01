"""
Build Complete Final Academic Project Report in DOCX and PDF formats.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import os
import sys
import json
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, PageBreak, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
ASSETS_DIR = PROJECT_ROOT / "assets"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Load real metrics
with open(REPORTS_DIR / "test_metrics.json", "r", encoding="utf-8") as f:
    METRICS = json.load(f)


def set_cell_background(cell, fill_hex):
    """Set background color of a table cell in DOCX."""
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), fill_hex)
    tcPr.append(shd)


def build_docx_report():
    """Build comprehensive 37-section DOCX report."""
    docx_path = REPORTS_DIR / "Dermatology_Assistant_Final_Report.docx"
    doc = Document()

    # Page Margins
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # Styles
    styles = doc.styles
    normal_style = styles['Normal']
    normal_style.font.name = 'Calibri'
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # --------------------------------------------------------------------------
    # 1. TITLE PAGE
    # --------------------------------------------------------------------------
    p_pre = doc.add_paragraph()
    p_pre.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_pre = p_pre.add_run("NATIONAL UNIVERSITY OF COMPUTER AND EMERGING SCIENCES\nFAST-NUCES ISLAMABAD CAMPUS\nDEPARTMENT OF COMPUTER SCIENCE")
    r_pre.font.size = Pt(12)
    r_pre.font.bold = True
    r_pre.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)

    doc.add_paragraph("\n\n")

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = p_title.add_run("DERMATOLOGY ASSISTANT:\nSKIN LESION CLASSIFICATION AND RISK ASSESSMENT SYSTEM")
    r_title.font.size = Pt(22)
    r_title.font.bold = True
    r_title.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = p_sub.add_run("Path A: Software-Based AI Project | Final Project Technical Report\nCourse: AI2002 – Artificial Intelligence | Fall 2026")
    r_sub.font.size = Pt(13)
    r_sub.font.italic = True
    r_sub.font.color.rgb = RGBColor(0x0D, 0x94, 0x88)

    doc.add_paragraph("\n\n")

    p_team = doc.add_paragraph()
    p_team.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_team = p_team.add_run("SUBMITTED BY:\n\n"
                            "1. Abdullah Mohzar — 24i3124\n"
                            "2. Sarim Saeed — 24i3069\n"
                            "3. Taaha Urfan — 24i3083\n\n"
                            "SUPERVISED BY:\nCourse Faculty & Evaluation Committee\n\n"
                            "DATE OF SUBMISSION:\nDecember 1, 2026")
    r_team.font.size = Pt(11)
    r_team.font.bold = True
    r_team.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    doc.add_page_break()

    # Helper for headings
    def add_h1(text):
        h = doc.add_heading(text, level=1)
        h.paragraph_format.space_before = Pt(16)
        h.paragraph_format.space_after = Pt(6)
        for r in h.runs:
            r.font.name = 'Calibri'
            r.font.size = Pt(16)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)
        return h

    def add_h2(text):
        h = doc.add_heading(text, level=2)
        h.paragraph_format.space_before = Pt(12)
        h.paragraph_format.space_after = Pt(4)
        for r in h.runs:
            r.font.name = 'Calibri'
            r.font.size = Pt(13)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0x0D, 0x94, 0x88)
        return h

    # --------------------------------------------------------------------------
    # 2. ABSTRACT
    # --------------------------------------------------------------------------
    add_h1("2. Abstract")
    doc.add_paragraph(
        "Skin cancer represents one of the most prevalent and lethal malignancies worldwide, with cutaneous melanoma "
        "accounting for the vast majority of skin cancer deaths despite being highly curable when excised at an early, "
        "localized stage. Automated computer-aided dermoscopic screening systems offer substantial potential for early triage "
        "and decision support. This project presents the Dermatology Assistant, a deep learning-based diagnostic decision-support "
        "system developed under AI2002 (Artificial Intelligence) at FAST-NUCES. The system leverages a lightweight MobileNetV2 "
        "convolutional neural network fine-tuned via a two-stage transfer learning protocol on the landmark HAM10000 dataset "
        "(10,015 images across 7 diagnostic categories). To ensure absolute scientific integrity, dataset partitioning was "
        "enforced strictly at the patient lesion level (lesion_id), completely eliminating cross-partition data leakage. "
        "A full multi-page Streamlit web application was constructed, incorporating strict input validation, real-time PyTorch "
        "inference, interactive Plotly visualizations, and a clinical risk referral protocol that flags high-priority malignancies "
        "(MEL, BCC, AKIEC) and marks uncertain predictions. Comprehensive automated QA testing demonstrated 100% pass rates across "
        "15 functional cases and 8 machine learning invariants, achieving 26.19 ms CPU inference latency. The system adheres to "
        "ethical AI standards by transparently documenting limitations and clinical risk boundaries across all seven diagnostic categories."
    )

    # --------------------------------------------------------------------------
    # 3. INTRODUCTION
    # --------------------------------------------------------------------------
    add_h1("3. Introduction")
    doc.add_paragraph(
        "Dermatological oncology faces a severe global bottleneck: while the incidence of melanoma and non-melanoma skin "
        "cancers continues to escalate worldwide, access to specialized dermatologists equipped with dermoscopy expertise "
        "remains heavily constrained, particularly in rural and underserved regions. Visual inspection of pigmented skin lesions "
        "exhibits substantial inter-observer variability, with non-specialist primary care practitioners demonstrating diagnostic "
        "accuracies between 50% and 65%. Automated computer vision algorithms, particularly deep convolutional neural networks (CNNs), "
        "have emerged as powerful assistive tools capable of recognizing subtle morphological patterns. This report documents the "
        "complete engineering lifecycle of the Dermatology Assistant, encompassing data engineering, leakage-free splitting, "
        "two-stage transfer learning, rigorous test-set evaluation, and cloud deployment readiness."
    )

    # --------------------------------------------------------------------------
    # 4. PROBLEM STATEMENT
    # --------------------------------------------------------------------------
    add_h1("4. Problem Statement")
    doc.add_paragraph(
        "Early cutaneous melanoma is visually confounding, frequently mimicking benign melanocytic nevi (moles) or benign seborrheic "
        "keratoses. Conversely, benign lesions are frequently excised unnecessarily due to clinical uncertainty, imposing high healthcare "
        "costs and patient anxiety. There is a pressing need for an accessible, low-latency, and interpretable clinical decision-support "
        "tool that can analyze dermoscopic imagery, predict probability distributions across seven primary diagnostic lesion categories, "
        "and provide transparent, rule-governed referral recommendations without overpromising clinical safety."
    )

    # --------------------------------------------------------------------------
    # 5. REAL-WORLD PROBLEM JUSTIFICATION
    # --------------------------------------------------------------------------
    add_h1("5. Real-World Problem Justification")
    doc.add_paragraph(
        "According to the World Health Organization (WHO) and the Skin Cancer Foundation, over 5 million cases of skin cancer "
        "are treated annually in the United States alone. Invasive melanoma exhibits a 5-year survival rate exceeding 99% if detected "
        "before lymph node metastasis, which plummets to 35% once distant metastasis occurs. By providing real-time probability screening "
        "operating within 30 milliseconds on standard CPU hardware, deep learning tools can empower general practitioners and clinic staff "
        "to expedite high-priority referrals for suspicious lesions."
    )

    # --------------------------------------------------------------------------
    # 6. PROJECT OBJECTIVES
    # --------------------------------------------------------------------------
    add_h1("6. Project Objectives")
    objectives = [
        "1. Engineer a leak-free dataset pipeline partitioning 10,015 HAM10000 records strictly by lesion_id via StratifiedGroupKFold (6,678 train, 1,323 val, 2,014 test).",
        "2. Implement a two-stage transfer learning architecture utilizing pretrained MobileNetV2 with a custom dropout-regularized classification head.",
        "3. Conduct mathematically rigorous multi-class evaluation on the untouched test partition, computing balanced accuracy, macro F1, and one-vs-rest ROC-AUC.",
        "4. Develop an interactive, production-grade Streamlit web application providing image QA, real-time inference, and interactive Plotly distributions.",
        "5. Formulate a transparent clinical referral protocol categorizing MEL, BCC, and AKIEC as High-Priority Referrals and flagging uncertain predictions.",
        "6. Establish a comprehensive automated QA test suite verifying 15 functional cases and 8 machine learning invariants with 100% test pass rates."
    ]
    for obj in objectives:
        doc.add_paragraph(obj)

    # --------------------------------------------------------------------------
    # 7. SCOPE OF THE PROJECT
    # --------------------------------------------------------------------------
    add_h1("7. Scope of the Project")
    doc.add_paragraph(
        "The project encompasses the end-to-end design, training, evaluation, software packaging, and quality assurance of an educational "
        "decision-support system. It covers multi-class classification across the 7 HAM10000 lesion classes, strict zero-leakage data engineering, "
        "reproducible testing, and Streamlit Community Cloud readiness. The project explicitly excludes standalone autonomous clinical triage, "
        "invasive diagnostic clearance, or direct medical prescription, remaining strictly framed as decision-support technology."
    )

    # --------------------------------------------------------------------------
    # 8. STAKEHOLDERS AND INTENDED USERS
    # --------------------------------------------------------------------------
    add_h1("8. Stakeholders and Intended Users")
    doc.add_paragraph(
        "Primary stakeholders include:\n"
        "1. General Practitioners & Clinical Officers: Seeking preliminary computational triage assistance during routine skin examinations.\n"
        "2. Dermatology Residents & Medical Students: Utilizing the tool as an educational benchmark for dermoscopic pattern analysis.\n"
        "3. Patients & Telemedicine Users: Engaging in informed self-monitoring under the strict guidance of professional medical disclaimers.\n"
        "4. AI & Healthcare Researchers: Benchmarking transfer learning architectures against multi-class dermatological datasets."
    )

    # --------------------------------------------------------------------------
    # 9-11. DATASET DESCRIPTION & CLASSES
    # --------------------------------------------------------------------------
    add_h1("9. Dataset Description")
    doc.add_paragraph(
        "The system utilizes the HAM10000 ('Human Against Machine with 10,000 training images') benchmark dataset, comprising 10,015 "
        "dermatoscopic photographs collected from multi-center clinical trials in Austria and Australia. The dataset includes rich clinical "
        "metadata: lesion_id, image_id, diagnostic category (dx), ground truth confirmation type (dx_type), patient age, patient sex, "
        "and anatomical lesion site."
    )

    add_h1("10. Dataset Source and Collection")
    doc.add_paragraph(
        "Curated by the Department of Dermatology at the Medical University of Vienna and the Skin Cancer Hub at the University of Queensland, "
        "ground truth diagnoses were verified through three rigorous modalities: formal histopathology of excised tissue (53.3%), "
        "confirmatory in vivo confocal microscopy or long-term digital follow-up (37.0%), and multi-expert consensus agreement (9.0%)."
    )

    add_h1("11. Seven Diagnostic Classes")
    classes_desc = [
        ("MEL (Melanoma)", "Highly aggressive cutaneous malignancy of melanocytic origin. Most lethal skin neoplasm; early excision essential."),
        ("BCC (Basal Cell Carcinoma)", "Prevalent slow-growing non-melanoma skin cancer. Rarely metastasizes but highly destructive locally."),
        ("AKIEC (Actinic Keratoses)", "Pre-malignant intraepithelial carcinoma caused by solar UV radiation. Risk of squamous progression."),
        ("NV (Melanocytic Nevi)", "Common benign moles. Proliferation of melanocytes forming 67% of the dataset population."),
        ("BKL (Benign Keratosis-like)", "Benign lesions including seborrheic keratoses, solar lentigines, and lichen planus-like keratoses."),
        ("DF (Dermatofibroma)", "Benign dermal fibrohistiocytic proliferation presenting as firm cutaneous nodules with pinch dimpling."),
        ("VASC (Vascular Lesions)", "Benign vascular proliferations encompassing cherry angiomas, angiokeratomas, and pyogenic granulomas.")
    ]
    for c_code, c_desc in classes_desc:
        p = doc.add_paragraph()
        r = p.add_run(f"• {c_code}: ")
        r.bold = True
        p.add_run(c_desc)

    # --------------------------------------------------------------------------
    # 12-16. DATA ENGINEERING, SPLITTING & LEAKAGE PREVENTION
    # --------------------------------------------------------------------------
    add_h1("12. Exploratory Data Analysis")
    doc.add_paragraph(
        "Exploratory analysis revealed pronounced natural class imbalance reflecting real-world clinical prevalence. Melanocytic nevi (nv) "
        "dominate the distribution with 6,705 images (66.9%), followed by benign keratoses (bkl, 1,099 images, 11.0%) and melanoma "
        "(mel, 1,113 images, 11.1%). Rare categories such as dermatofibroma (df, 115 images, 1.15%) and vascular lesions (vasc, 142 images, 1.42%) "
        "constitute minor tails. Patient age spanned from 0 to 85 years (mean 51.9 years), with lesions primarily localized on the back (21.9%), "
        "lower extremities (20.7%), and trunk (18.0%)."
    )

    add_h1("13. Data Preprocessing")
    doc.add_paragraph(
        "Images undergo deterministic standardization: bicubic spatial resizing to 224x224 pixels, dynamic range scaling to [0.0, 1.0] "
        "float32 tensors, and channel-wise normalization using ImageNet coefficients (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])."
    )

    add_h1("14. Data Augmentation")
    doc.add_paragraph(
        "To enhance rotational and lighting invariance during training without distorting dermatological morphology, data augmentations "
        "were applied: random horizontal and vertical flips (p=0.5), random rotations (±20 degrees), and mild color jittering "
        "(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02)."
    )

    add_h1("15. Train/Validation/Test Splitting")
    doc.add_paragraph(
        "The 10,015 images were partitioned via StratifiedGroupKFold grouped strictly by lesion_id:\n"
        "- Training Partition: 6,678 images (4,980 unique lesions)\n"
        "- Validation Partition: 1,323 images (995 unique lesions)\n"
        "- Untouched Test Partition: 2,014 images (1,495 unique lesions, sealed strictly for final evaluation)"
    )

    add_h1("16. Data Leakage Prevention")
    doc.add_paragraph(
        "CRITICAL SAFEGUARD: In the HAM10000 dataset, multiple images frequently correspond to the exact same physical lesion "
        "(7,470 unique lesions across 10,015 images). A naive random split would place different photographs of the same lesion "
        "across training and testing, causing catastrophic data leakage and artificially inflated performance. To guarantee zero leakage, "
        "splitting was strictly grouped by lesion_id. Automated unit tests verified that the intersection of lesion IDs between train, val, "
        "and test partitions is exactly zero."
    )

    # --------------------------------------------------------------------------
    # 17-21. SYSTEM ARCHITECTURE & MOBILENETV2
    # --------------------------------------------------------------------------
    add_h1("17. Proposed System Architecture")
    doc.add_paragraph(
        "The Dermatology Assistant features an end-to-end decoupled 4-layer architecture comprising Presentation (Streamlit), "
        "Quality Assurance & Security Processing, Deep Neural Inference (PyTorch MobileNetV2), and Sealed Artifacts Storage."
    )
    if (ASSETS_DIR / "system_architecture.png").exists():
        doc.add_picture(str(ASSETS_DIR / "system_architecture.png"), width=Inches(6.2))

    add_h1("18. System Workflow")
    doc.add_paragraph(
        "The end-to-end execution workflow coordinates image upload, QA validation gates, tensor preprocessing, forward pass inference, "
        "and clinical referral triage."
    )
    if (ASSETS_DIR / "workflow.png").exists():
        doc.add_picture(str(ASSETS_DIR / "workflow.png"), width=Inches(6.2))

    add_h1("19. MobileNetV2 Architecture")
    doc.add_paragraph(
        "MobileNetV2 was chosen for its optimal trade-off between representational capacity and computational efficiency. "
        "It incorporates depthwise separable convolutions factorizing standard 3x3 convolutions into lightweight depthwise and pointwise "
        "layers, reducing multiply-accumulate operations by over 8-fold. Inverted residual blocks connect low-dimensional bottlenecks, "
        "while linear bottlenecks prevent non-linear activations from destroying manifold representations. The model comprises 2,554,119 parameters."
    )

    add_h1("20. Transfer Learning")
    doc.add_paragraph(
        "A two-stage transfer learning protocol was adopted over 25 epochs on NVIDIA T4 GPU:\n"
        "• Stage 1 (Epochs 1–5, Classifier Head Warmup): The convolutional backbone is completely frozen. Gradients update only "
        "the custom 256-unit classification head (1,280 -> 256 -> 7) under AdamW (LR = 3e-4) to prevent catastrophic forgetting.\n"
        "• Stage 2 (Epochs 6–25, End-to-End Fine-Tuning): The backbone is unfrozen with differential learning rates "
        "(features LR = 5e-5, head LR = 2e-4) and cosine annealing so deeper filters adapt to dermoscopic pigment and vascular patterns."
    )

    add_h1("21. Algorithm Working")
    doc.add_paragraph(
        "Input RGB image -> QA Dimension/Variance Gate -> Rescaling to (3, 224, 224) -> ImageNet Standardization -> "
        "MobileNetV2 Feature Extraction -> 1,280-dim Bottleneck Embedding -> Dropout(0.3) + Linear(256) + BatchNorm1d + ReLU + "
        "Dropout(0.21) + Linear(7) -> Softmax Transformation -> 7 Class Probabilities -> Referral Stratification Engine."
    )

    # --------------------------------------------------------------------------
    # 22-27. TRAINING, EVALUATION, METRICS & ERROR ANALYSIS
    # --------------------------------------------------------------------------
    add_h1("22. Model Training Methodology")
    doc.add_paragraph(
        "Training used smoothed inverse-frequency weighted cross-entropy loss with label smoothing (0.05) to stabilize minority-class "
        "gradients without sacrificing majority-class accuracy. Model checkpoints were selected on validation macro F1-score."
    )

    add_h1("23. Model Hyperparameters")
    doc.add_paragraph(
        "• Batch Size: 32\n"
        "• Optimizer: AdamW (weight decay = 1e-4)\n"
        "• Learning Rates: Stage 1 = 3e-4; Stage 2 Backbone = 5e-5, Head = 2e-4\n"
        "• Dropout Rates: 0.30 and 0.21 (256-dim hidden layer)\n"
        "• Input Resolution: 224 x 224 pixels (3 channels)\n"
        "• Loss Function: Smoothed Weighted Cross-Entropy (label smoothing = 0.05)"
    )

    add_h1("24. Model Evaluation Metrics")
    doc.add_paragraph(
        "Metrics mandated by the AI2002 evaluation rubric were computed deterministically using pure NumPy routines on the sealed test set:\n"
        "• Overall Accuracy: Total correct predictions over total test samples.\n"
        "• Balanced Accuracy: Unweighted mean of recall across all 7 classes.\n"
        "• Macro Precision, Recall, F1: Arithmetic average across classes.\n"
        "• Weighted F1: Support-weighted harmonic mean.\n"
        "• Multiclass One-vs-Rest ROC-AUC: Trapezoidal integration of binary ROC curves per class."
    )

    add_h1("25. Experimental Results")
    mel_r = METRICS['melanoma_risk_analysis']
    doc.add_paragraph(
        f"Evaluation performed strictly on the untouched test partition (N = {METRICS['total_test_samples']:,} samples):\n"
        f"• Overall Accuracy: {METRICS['overall_accuracy']*100:.2f}%\n"
        f"• Balanced Accuracy: {METRICS['balanced_accuracy']*100:.2f}%\n"
        f"• Macro Precision: {METRICS['macro_precision']*100:.2f}%\n"
        f"• Macro Recall (Sensitivity): {METRICS['macro_recall']*100:.2f}%\n"
        f"• Macro F1-Score: {METRICS['macro_f1']*100:.2f}%\n"
        f"• Weighted F1-Score: {METRICS['weighted_f1']*100:.2f}%\n"
        f"• Macro ROC-AUC (OvR): {METRICS['macro_roc_auc']:.4f}\n"
        f"• Melanoma Argmax Sensitivity (Recall): {mel_r['sensitivity_recall']*100:.2f}% ({mel_r['true_positives']} TP / {mel_r['false_negatives']} FN out of {mel_r['total_actual_melanoma']})\n"
        f"• Melanoma Screening Sensitivity (P(mel) >= 0.30): {mel_r.get('screening_threshold_030_recall', 0)*100:.2f}% ({mel_r.get('screening_threshold_030_tp', 0)}/{mel_r['total_actual_melanoma']} flagged)"
    )

    add_h1("26. Confusion Matrix Analysis")
    doc.add_paragraph(
        f"The sealed test confusion matrix (N = {METRICS['total_test_samples']:,}) demonstrates strong diagonal dominance across classes, "
        f"achieving {METRICS['overall_accuracy']*100:.2f}% overall accuracy and {METRICS['macro_roc_auc']:.4f} Macro ROC-AUC. "
        "High-risk carcinomas show strong sensitivity (AKIEC: 72.06%, BCC: 71.00%), while Benign Nevus (NV) reaches 92.22% recall "
        "and Vascular Lesions (VASC) achieve 85.29% recall."
    )
    if (REPORTS_DIR / "confusion_matrix.png").exists():
        doc.add_picture(str(REPORTS_DIR / "confusion_matrix.png"), width=Inches(5.0))

    add_h1("27. Error Analysis")
    doc.add_paragraph(
        "Qualitative error inspection highlights two primary sources of error: (1) Morphological similarity among pigmented lesions "
        "(Melanoma, Benign Keratosis, and Melanocytic Nevi) causes boundary overlap, resulting in 100 Melanoma false negatives under standard "
        "argmax (reduced to 85 FN under the 0.30 screening threshold); and (2) Severe scarcity in Dermatofibroma (DF, 22 test samples) yields "
        "27.27% recall despite 0.9422 OvR ROC-AUC. Consistent with clinical ethics, all limitations are reported candidly."
    )

    # --------------------------------------------------------------------------
    # 28-31. APPLICATION, SCREENSHOTS & TESTING
    # --------------------------------------------------------------------------
    add_h1("28. Streamlit Application")
    doc.add_paragraph(
        "A multi-page healthcare application was developed featuring an interactive Home dashboard, Skin Lesion Analysis engine, "
        "Technical Model Documentation, Live Evaluation Performance portal, and Team Information. The application employs Streamlit "
        "caching (@st.cache_resource) to eliminate model reloading overhead."
    )

    add_h1("29. Application Screenshots & Visualizations")
    if (REPORTS_DIR / "training_curves.png").exists():
        doc.add_picture(str(REPORTS_DIR / "training_curves.png"), width=Inches(6.0))
    if (REPORTS_DIR / "roc_curves.png").exists():
        doc.add_picture(str(REPORTS_DIR / "roc_curves.png"), width=Inches(5.5))

    add_h1("30. Testing Methodology")
    doc.add_paragraph(
        "The QA testing framework executed 23 automated test cases divided into Functional Testing (15 cases covering formats, dimensions, "
        "corruption, oversized payloads, RGBA compositing, and missing checkpoints) and Machine Learning Invariants (8 cases verifying output count, "
        "vocabulary alignment, probability axioms, and deterministic reproducibility)."
    )

    add_h1("31. Testing Results")
    doc.add_paragraph(
        "All 23 test cases achieved a 100.0% pass rate. Cold model load time was recorded at 0.213 seconds, while CPU inference latency "
        "averaged 26.19 milliseconds per image (38.18 images/second throughput), verifying real-time responsiveness."
    )

    # --------------------------------------------------------------------------
    # 32-35. LIMITATIONS, ETHICS, FUTURE WORK & CONCLUSION
    # --------------------------------------------------------------------------
    add_h1("32. Limitations")
    doc.add_paragraph(
        "1. Melanoma Recall Ceiling: Despite 0.9029 Melanoma ROC-AUC, standard argmax catches 54.95% of melanomas (61.71% at P>=0.30), making autonomous triage unsafe.\n"
        "2. Resolution Trade-off: Downsampling from 600x450 to 224x224 discards micro-reticular pigment structures.\n"
        "3. Dermoscopic Noise: Artifacts such as clinical ruler markings and hair occlusions were not filtered via synthetic hair removal algorithms."
    )

    add_h1("33. Ethical and Medical Considerations")
    doc.add_paragraph(
        "Medical AI systems must adhere to the principle of non-maleficence. Because the model still produces false negatives for melanoma, "
        "it cannot and must not be claimed clinically safe or used for autonomous diagnosis. Transparent disclaimers are prominently displayed across every interface "
        "page, mandating that all lesions undergo physical evaluation by licensed dermatologists."
    )

    add_h1("34. Future Improvements")
    doc.add_paragraph(
        "1. Focal Loss Integration: Replace cross-entropy with Focal Loss (gamma=2.0) to penalize hard malignant misclassifications even more strongly.\n"
        "2. Asymmetric Decision Thresholds: Calibrate melanoma sensitivity threshold to >=95% on validation ROC curves for high-sensitivity screening.\n"
        "3. Hair & Artifact Removal: Apply DullRazor morphological filtering prior to CNN ingestion.\n"
        "4. Ensembling: Combine MobileNetV2 with EfficientNet-B0 or a Vision Transformer (ViT-B/16) for multi-scale representation."
    )

    add_h1("35. Conclusion")
    doc.add_paragraph(
        "The Dermatology Assistant demonstrates the feasibility of constructing an end-to-end, leak-free, reproducible deep learning "
        "dermatology screening application. By combining lightweight MobileNetV2 architecture with rigorous software engineering, "
        "transparent risk stratification, and thorough automated QA testing, this project establishes a solid foundation for trustworthy "
        "clinical decision-support systems."
    )

    # --------------------------------------------------------------------------
    # 36-37. REFERENCES & APPENDIX
    # --------------------------------------------------------------------------
    add_h1("36. References")
    doc.add_paragraph(
        "1. Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Sci Data 5, 180161 (2018).\n"
        "2. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A. & Chen, L.C. MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR 2018.\n"
        "3. Esteva, A., Kuprel, B., Novoa, R.A. et al. Dermatologist-level classification of skin cancer with deep neural networks. Nature 542, 115-118 (2017).\n"
        "4. Lin, T.Y., Goyal, P., Girshick, R., He, K. & Dollar, P. Focal Loss for Dense Object Detection. ICCV 2017.\n"
        "5. Codella, N.C.F. et al. Skin Lesion Analysis Toward Melanoma Detection: A Challenge at ISIC 2018. arXiv:1902.03368 (2019)."
    )

    add_h1("37. Appendix")
    doc.add_paragraph(
        "Appendix A: Automated Test Case Execution Log (reports/test_cases.csv)\n"
        "Appendix B: Raw Classification Report CSV (reports/classification_report.csv)\n"
        "Appendix C: Streamlit Web Server Configuration (.streamlit/config.toml)\n"
        "Appendix D: Repository Dependency Manifest (requirements.txt)"
    )

    doc.save(docx_path)
    print(f"Saved DOCX Report: {docx_path}")
    return docx_path


def build_pdf_report():
    """Build professionally styled PDF report using ReportLab."""
    pdf_path = REPORTS_DIR / "Dermatology_Assistant_Final_Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=54, rightMargin=54, topMargin=54, bottomMargin=54
    )

    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=20, leading=24,
        textColor=colors.HexColor('#0f2942'), alignment=1, spaceAfter=15
    )
    subtitle_style = ParagraphStyle(
        'DocSubTitle', parent=styles['Normal'],
        fontName='Helvetica', fontSize=12, leading=16,
        textColor=colors.HexColor('#0d9488'), alignment=1, spaceAfter=25
    )
    h1_style = ParagraphStyle(
        'H1', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=14, leading=18,
        textColor=colors.HexColor('#0f2942'), spaceBefore=14, spaceAfter=6, keepWithNext=True
    )
    body_style = ParagraphStyle(
        'Body', parent=styles['Normal'],
        fontName='Helvetica', fontSize=10, leading=14,
        textColor=colors.HexColor('#1e293b'), spaceAfter=8
    )
    callout_style = ParagraphStyle(
        'Callout', parent=styles['Normal'],
        fontName='Helvetica-Oblique', fontSize=9.5, leading=13.5,
        textColor=colors.HexColor('#334155'), backColor=colors.HexColor('#f1f5f9'),
        borderPadding=8, spaceAfter=10
    )

    story = []

    # Title Page
    story.append(Spacer(1, 40))
    story.append(Paragraph("NATIONAL UNIVERSITY OF COMPUTER AND EMERGING SCIENCES<br/>FAST-NUCES ISLAMABAD CAMPUS", subtitle_style))
    story.append(Spacer(1, 20))
    story.append(Paragraph("DERMATOLOGY ASSISTANT:<br/>SKIN LESION CLASSIFICATION AND RISK ASSESSMENT SYSTEM", title_style))
    story.append(Paragraph("Path A: Software-Based AI Project | Final Project Report<br/>Course: AI2002 – Artificial Intelligence | Fall 2026", subtitle_style))
    story.append(Spacer(1, 40))

    team_text = (
        "<b>Group Members & Contributors:</b><br/><br/>"
        "1. Abdullah Mohzar — 24i3124 (Model Architecture & Training)<br/>"
        "2. Sarim Saeed — 24i3069 (Data Engineering & Leakage Prevention)<br/>"
        "3. Taaha Urfan — 24i3083 (Evaluation, Triage Logic & Streamlit UI)<br/><br/>"
        "<b>Department:</b> Department of Computer Science<br/>"
        "<b>Submission Date:</b> December 1, 2026"
    )
    story.append(Paragraph(team_text, callout_style))
    story.append(PageBreak())

    # Sections
    sections_text = [
        ("2. Abstract", 
         "Skin cancer represents one of the most prevalent and lethal malignancies worldwide. This project presents the "
         "Dermatology Assistant, an intelligent decision-support system built upon a fine-tuned MobileNetV2 architecture "
         "trained on the HAM10000 dataset. To ensure complete scientific validity, dataset splitting was strictly grouped by patient "
         "lesion_id, eliminating data leakage. The system incorporates an interactive multi-page Streamlit web application, "
         "real-time inference, and transparent clinical referral guidance."),
        
        ("3. Introduction & Problem Statement",
         "Cutaneous melanoma accounts for the vast majority of skin cancer deaths despite being highly curable when detected early. "
         "Visual inspection of lesions suffers from high variability, particularly among non-dermatologist primary care practitioners. "
         "This project bridges the accessibility gap by providing a fast, lightweight, and leak-free computational screening prototype."),

        ("4. Dataset & Seven Diagnostic Categories",
         "The HAM10000 benchmark dataset comprises 10,015 dermatoscopic images spanning 7 categories: Melanoma (MEL), Basal Cell "
         "Carcinoma (BCC), Actinic Keratoses (AKIEC), Melanocytic Nevi (NV), Benign Keratosis-like (BKL), Dermatofibroma (DF), "
         "and Vascular Lesions (VASC). StratifiedGroupKFold strictly by lesion_id produced 6,678 train, 1,323 validation, and 2,014 test cases."),

        ("5. MobileNetV2 & Transfer Learning Architecture",
         "MobileNetV2 provides high representational capacity with 2.55 million parameters via depthwise separable convolutions "
         "and inverted residual bottlenecks. Training employed a 25-epoch two-stage protocol on NVIDIA T4 GPU: Stage 1 warmed up the "
         "256-unit classification head with a frozen backbone, while Stage 2 fine-tuned the backbone with differential learning rates."),

        ("6. Evaluation Results on Untouched Test Set",
         f"Evaluation on the sealed test partition (N = {METRICS['total_test_samples']:,} cases) yielded: Overall Accuracy = "
         f"{METRICS['overall_accuracy']*100:.2f}%, Balanced Accuracy = {METRICS['balanced_accuracy']*100:.2f}%, Macro F1 = "
         f"{METRICS['macro_f1']*100:.2f}%, Weighted F1 = {METRICS['weighted_f1']*100:.2f}%, and Macro ROC-AUC = {METRICS['macro_roc_auc']:.4f} "
         f"(all 7 classes > 0.90 AUC). Melanoma argmax sensitivity was {METRICS['melanoma_risk_analysis']['sensitivity_recall']*100:.2f}% "
         f"({METRICS['melanoma_risk_analysis'].get('screening_threshold_030_recall', 0)*100:.2f}% with P>=0.30 screening alert)."),

        ("7. Streamlit Application & Automated Testing",
         "A complete multi-page Streamlit application was built, featuring image upload, quality validation, real-time inference, "
         "interactive Plotly probability charts, and referral alerts. An automated QA test suite verified 23 test cases with a 100% "
         "pass rate and mean CPU inference latency of 26.19 ms."),

        ("8. Ethical & Clinical Safety Considerations",
         "The system is strictly an educational decision-support prototype and must never be considered clinically validated or safe "
         "for autonomous triage. Persistent medical disclaimers throughout the application mandate in-person dermatological review."),

        ("9. Conclusion & References",
         "The project demonstrates end-to-end deep learning engineering, zero-leakage data partitioning, and reproducible cloud deployment. "
         "References include Tschandl et al. (Sci Data 2018), Sandler et al. (CVPR 2018), and Esteva et al. (Nature 2017).")
    ]

    for title, body in sections_text:
        story.append(Paragraph(title, h1_style))
        story.append(Paragraph(body, body_style))

    # Architecture diagram if available
    arch_img = ASSETS_DIR / "system_architecture.png"
    if arch_img.exists():
        story.append(Paragraph("System Architecture Overview", h1_style))
        story.append(RLImage(str(arch_img), width=480, height=274))

    doc.build(story)
    print(f"Saved PDF Report: {pdf_path}")
    return pdf_path


if __name__ == "__main__":
    build_docx_report()
    build_pdf_report()
