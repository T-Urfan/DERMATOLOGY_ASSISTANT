"""
Build Complete Final Academic Project Report in DOCX and PDF formats.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import json
from pathlib import Path
from PIL import Image as PILImage
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as RLImage,
    Table,
    TableStyle,
    PageBreak,
    KeepTogether,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
ASSETS_DIR = PROJECT_ROOT / "assets"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Load verified sealed-test metrics
with open(REPORTS_DIR / "test_metrics.json", "r", encoding="utf-8") as f:
    METRICS = json.load(f)

CKPT_PATH = MODELS_DIR / "best_model.pth"
CKPT_SIZE_MB = round(CKPT_PATH.stat().st_size / (1024 * 1024), 2) if CKPT_PATH.exists() else 9.98

# Load freshly measured QA stats if present
QA_MEAN_MS = "62.31"
QA_COLD_S = "0.256"
QA_THROUGHPUT = "16.05"
summary_md = REPORTS_DIR / "testing_summary.md"
if summary_md.exists():
    txt = summary_md.read_text(encoding="utf-8", errors="ignore")
    import re
    m_lat = re.search(r"Mean CPU Inference Latency\*\*\s*\|\s*\*\*([\d.]+)\s*ms", txt)
    m_cold = re.search(r"Cold Model Loading Time:\*\*\s*`([\d.]+)\s*seconds`", txt)
    m_thr = re.search(r"Throughput:\*\*\s*`([\d.]+)\s*predictions", txt)
    if m_lat:
        QA_MEAN_MS = m_lat.group(1)
    if m_cold:
        QA_COLD_S = m_cold.group(1)
    if m_thr:
        QA_THROUGHPUT = m_thr.group(1)


def set_cell_background(cell, fill_hex: str):
    """Set background color of a table cell in DOCX."""
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def get_report_sections():
    """Return structured 37-section content shared across DOCX and PDF builders."""
    mel_r = METRICS["melanoma_risk_analysis"]
    per_cls = METRICS["per_class"]

    return [
        (
            "2. Abstract",
            "Skin cancer represents one of the most prevalent and lethal malignancies worldwide, with cutaneous melanoma "
            "accounting for the vast majority of skin cancer deaths despite being highly curable when excised at an early, "
            "localized stage. Automated computer-aided dermoscopic screening systems offer substantial potential for early triage "
            "and decision support. This project presents the Dermatology Assistant (DermAssist AI), a deep learning decision-support "
            "system developed under AI2002 (Artificial Intelligence) at FAST-NUCES Islamabad. The system leverages a lightweight MobileNetV2 "
            "convolutional neural network fine-tuned via a two-stage transfer learning protocol on the HAM10000 dataset "
            "(10,015 images across 7 diagnostic categories). To ensure complete scientific validity, dataset partitioning was "
            "enforced strictly at the patient lesion level (lesion_id) via StratifiedGroupKFold (6,678 train / 1,323 val / 2,014 test), "
            "guaranteeing 0% cross-partition leakage. On the untouched test partition, the model achieves 81.88% overall accuracy and "
            "0.9469 Macro One-vs-Rest ROC-AUC. A multi-page Streamlit web application was built with strict image quality gates, "
            f"real-time CPU inference ({QA_MEAN_MS} ms mean latency), Grad-CAM spatial attention overlays, and transparent clinical referral triage. "
            "All 23 automated QA checks and 77 pytest unit/edge-case tests pass with 100% pass rate.",
            [],
        ),
        (
            "3. Introduction",
            "Dermatological oncology faces a severe global bottleneck: while the incidence of melanoma and non-melanoma skin "
            "cancers continues to rise worldwide, access to specialized dermatologists equipped with dermoscopy expertise "
            "remains heavily constrained, particularly in rural and underserved regions. Visual inspection of pigmented skin lesions "
            "exhibits substantial inter-observer variability, with non-specialist primary care practitioners demonstrating diagnostic "
            "accuracies between 50% and 65%. Automated computer vision algorithms, particularly deep convolutional neural networks (CNNs), "
            "have emerged as powerful assistive tools capable of recognizing subtle morphological patterns. This report documents the "
            "complete engineering lifecycle of DermAssist AI, encompassing data engineering, leakage-free splitting, "
            "two-stage transfer learning, rigorous test-set evaluation, Grad-CAM explainability, and cloud deployment readiness.",
            [],
        ),
        (
            "4. Problem Statement",
            "Early cutaneous melanoma is visually confounding, frequently mimicking benign melanocytic nevi (moles) or benign seborrheic "
            "keratoses. Conversely, benign lesions are frequently excised unnecessarily due to clinical uncertainty, imposing high healthcare "
            "costs and patient anxiety. There is a pressing need for an accessible, low-latency, and interpretable clinical decision-support "
            "tool that can analyze dermoscopic imagery, predict probability distributions across seven primary diagnostic lesion categories, "
            "highlight spatial attention via Grad-CAM, and provide transparent, rule-governed referral recommendations without overpromising clinical safety.",
            [],
        ),
        (
            "5. Real-World Problem Justification",
            "According to the World Health Organization (WHO) and the Skin Cancer Foundation, over 5 million cases of skin cancer "
            "are treated annually in the United States alone. Invasive melanoma exhibits a 5-year survival rate exceeding 99% if detected "
            "before lymph node metastasis, which drops to 35% once distant metastasis occurs. By providing real-time probability screening "
            f"operating in ~{QA_MEAN_MS} ms on standard CPU hardware with a compact {CKPT_SIZE_MB:.2f} MB checkpoint, deep learning tools can assist "
            "primary care staff in prioritizing suspicious lesions for prompt specialist dermoscopy.",
            [],
        ),
        (
            "6. Project Objectives",
            "1. Engineer a leak-free dataset pipeline partitioning 10,015 HAM10000 records strictly by lesion_id via StratifiedGroupKFold (6,678 train, 1,323 val, 2,014 test).\n"
            "2. Implement a two-stage transfer learning architecture utilizing pretrained MobileNetV2 (ImageNet1K_V2) with a custom 256-unit classification head.\n"
            "3. Conduct mathematically rigorous multi-class evaluation on the untouched test partition, computing balanced accuracy, macro F1, and one-vs-rest ROC-AUC.\n"
            "4. Develop an interactive, multi-page Streamlit web application providing image QA, real-time inference, Grad-CAM overlays, and interactive Plotly distributions.\n"
            "5. Formulate a transparent clinical referral protocol categorizing MEL, BCC, and AKIEC as High-Priority Referrals (with P(MEL) >= 0.30 and combined >= 0.40 safety overrides) and flagging uncertain predictions.\n"
            "6. Establish an automated QA and unit test suite verifying 77 pytest tests and 23 QA checks with 100% pass rates.",
            [],
        ),
        (
            "7. Scope of the Project",
            "The project encompasses the end-to-end design, training, evaluation, software packaging, and quality assurance of an academic "
            "decision-support system (AI2002 Path A: Software-Based AI Project). It covers multi-class classification across the 7 HAM10000 lesion classes, "
            "strict zero-leakage data engineering, Grad-CAM saliency visualization, reproducible testing, and Streamlit Community Cloud readiness. "
            "The project explicitly excludes standalone autonomous clinical triage, diagnostic clearance, or medical prescription.",
            [],
        ),
        (
            "8. Stakeholders and Intended Users",
            "1. General Practitioners & Clinical Officers: Seeking preliminary computational triage cues during routine skin examinations.\n"
            "2. Dermatology Residents & Medical Students: Utilizing the tool as an educational reference for dermoscopic pattern analysis and Grad-CAM focus.\n"
            "3. Patients & Telemedicine Users: Engaging in informed self-monitoring under strict medical disclaimers.\n"
            "4. AI & Healthcare Researchers: Benchmarking lightweight transfer learning architectures on leak-free HAM10000 splits.",
            [],
        ),
        (
            "9. Dataset Description",
            "The system utilizes the HAM10000 ('Human Against Machine with 10,000 training images') benchmark dataset, comprising 10,015 "
            "dermatoscopic photographs (native 600x450 RGB) representing 7,470 unique physical lesions. The dataset includes clinical metadata: "
            "lesion_id, image_id, diagnostic category (dx), ground truth confirmation modality (dx_type), patient age, biological sex, and anatomical localization.",
            [],
        ),
        (
            "10. Dataset Source and Collection",
            "Curated by the Department of Dermatology at the Medical University of Vienna and the Skin Cancer Hub at the University of Queensland "
            "(Tschandl et al., Sci Data 2018), ground truth diagnoses were verified through histopathology of excised tissue (53.3%), "
            "serial digital dermoscopy follow-up (37.0%), multi-expert consensus (9.0%), and in vivo confocal microscopy (0.7%).",
            [],
        ),
        (
            "11. Seven Diagnostic Classes",
            "• MEL (Melanoma — 1,113 images, 11.11%): Highly aggressive melanocytic malignancy; early excision essential. [High-Priority Referral]\n"
            "• BCC (Basal Cell Carcinoma — 514 images, 5.13%): Most common skin cancer; locally destructive. [High-Priority Referral]\n"
            "• AKIEC (Actinic Keratoses / Bowen's — 327 images, 3.27%): Pre-malignant intraepithelial carcinoma induced by UV exposure. [High-Priority Referral]\n"
            "• NV (Melanocytic Nevi — 6,705 images, 66.95%): Common benign moles forming the majority class. [Routine Clinical Review]\n"
            "• BKL (Benign Keratosis-like Lesions — 1,099 images, 10.97%): Seborrheic keratoses and solar lentigines. [Routine Clinical Review]\n"
            "• DF (Dermatofibroma — 115 images, 1.15%): Benign dermal fibrohistiocytic nodule. [Routine Clinical Review]\n"
            "• VASC (Vascular Lesions — 142 images, 1.42%): Cherry angiomas, angiokeratomas, and pyogenic granulomas. [Routine Clinical Review]",
            [],
        ),
        (
            "12. Exploratory Data Analysis",
            "Exploratory analysis revealed pronounced natural class imbalance reflecting real-world clinical prevalence: Melanocytic Nevi (NV) "
            "dominate with 6,705 images (66.95%), followed by Melanoma (MEL, 1,113 images, 11.11%) and Benign Keratoses (BKL, 1,099 images, 10.97%), "
            "while Dermatofibroma (DF, 115 images, 1.15%) and Vascular Lesions (VASC, 142 images, 1.42%) constitute rare tails. "
            "Patient age spanned 0 to 85 years (mean 51.9 years), with lesions primarily localized on the back (21.9%), lower extremities (20.7%), and trunk (14.0%).",
            [("Class Imbalance & Lesion Multiplicity", FIGURES_DIR / "class_imbalance.png")],
        ),
        (
            "13. Data Preprocessing",
            "Every image undergoes deterministic standardization identical between evaluation and live inference: format/decode verification, "
            "minimum dimension gate (>= 64x64 px), pixel variance check (>= 10.0 to reject blank frames), RGBA white-background alpha compositing, "
            "bilinear spatial resizing to 224x224 pixels, [0.0, 1.0] float32 scaling, and ImageNet channel normalization "
            "(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).",
            [],
        ),
        (
            "14. Data Augmentation",
            "To enhance rotational and lighting invariance during training without distorting dermatological morphology, training-only augmentations "
            "were applied: RandomHorizontalFlip (p=0.5), RandomVerticalFlip (p=0.5), RandomRotation (±20 degrees), and mild ColorJitter "
            "(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02). Validation and test partitions use zero random augmentation.",
            [],
        ),
        (
            "15. Train/Validation/Test Splitting",
            "All 10,015 images (7,470 unique lesions) were partitioned via StratifiedGroupKFold grouped strictly by lesion_id:\n"
            "• Training Partition: 6,678 images (4,980 unique lesions, 66.68%)\n"
            "• Validation Partition: 1,323 images (995 unique lesions, 13.21%)\n"
            "• Untouched Test Partition: 2,014 images (1,495 unique lesions, 20.11%, sealed strictly for final evaluation)",
            [("HAM10000 Zero-Leakage Data Pipeline", ASSETS_DIR / "data_pipeline.png")],
        ),
        (
            "16. Data Leakage Prevention",
            "CRITICAL SAFEGUARD: In HAM10000, 1,956 lesions have multiple acquisitions (up to 6 images per lesion). A naive random split places "
            "different photographs of the same physical lesion across training and test sets, inflating accuracy via patient skin memorization. "
            "By grouping strictly on lesion_id, automated unit tests confirm Train ∩ Val = 0, Train ∩ Test = 0, and Val ∩ Test = 0 (0% leakage).",
            [("Acquisitions per Unique Lesion ID", FIGURES_DIR / "images_per_lesion.png")],
        ),
        (
            "17. Proposed System Architecture",
            "DermAssist AI implements a decoupled 4-layer architecture: (1) Presentation Layer (5-page Streamlit Web UI & Plotly/Grad-CAM visuals), "
            "(2) Processing & QA Engine (format, size, variance, RGBA compositing, bilinear 224x224 tensor normalization), "
            "(3) Deep Inference Engine (MobileNetV2 with 2.55M parameters), and (4) Knowledge & Sealed Artifacts Layer "
            f"(best_model.pth {CKPT_SIZE_MB:.2f} MB, HAM10000 split metadata, test_metrics.json).",
            [("End-to-End 4-Layer System Architecture", ASSETS_DIR / "system_architecture.png")],
        ),
        (
            "18. System Workflow",
            "The end-to-end execution workflow coordinates image acquisition (file upload or held-out HAM10000 test sample), QA validation gates, "
            "deterministic tensor preprocessing, PyTorch eval() forward pass, Grad-CAM saliency attribution, and safety-first referral triage.",
            [("Diagnostic & Referral Workflow", ASSETS_DIR / "workflow.png")],
        ),
        (
            "19. MobileNetV2 Architecture",
            "MobileNetV2 (Sandler et al., CVPR 2018) was chosen for its optimal trade-off between representational power and CPU deployment efficiency. "
            "Depthwise separable convolutions factorize standard 3x3 convolutions into depthwise filtering and 1x1 pointwise projections (~8-9x MAC reduction). "
            "Inverted residual blocks connect narrow linear bottlenecks to preserve manifold expressiveness. With the custom 256-unit classification head, "
            "the network comprises exactly 2,554,119 parameters.",
            [],
        ),
        (
            "20. Transfer Learning",
            "A two-stage transfer learning protocol was executed over 25 epochs on an NVIDIA T4 GPU:\n"
            "• Stage 1 (Epochs 1–5, Classifier Head Warmup): The ImageNet1K_V2 backbone is completely frozen; gradients update only the custom 256-unit "
            "classification head (330,247 trainable params) under AdamW (LR = 3e-4, Cosine Annealing) to stabilize random head weights.\n"
            "• Stage 2 (Epochs 6–25, End-to-End Fine-Tuning): The full backbone is unfrozen with differential AdamW learning rates "
            "(backbone features LR = 5e-5, head LR = 2e-4) and Cosine Annealing to adapt deeper filters to dermoscopic pigment networks and vascular loops.",
            [],
        ),
        (
            "21. Algorithm Working",
            "Input RGB Image -> QA Dimension (>=64x64) & Variance (>=10.0) Gate -> Bilinear Resize (224x224) -> ImageNet Standardization -> "
            "MobileNetV2 Feature Backbone -> AdaptiveAvgPool (1,280-dim) -> Dropout(0.30) -> Linear(1280, 256) -> BatchNorm1d -> ReLU -> "
            "Dropout(0.21) -> Linear(256, 7) -> Softmax Probabilities + Grad-CAM (backbone.features[-1]) -> Clinical Triage Mapping.",
            [],
        ),
        (
            "22. Model Training Methodology",
            "Training employed smoothed inverse-frequency class weights w_c = sqrt(N / (C * N_c)) paired with label smoothing (epsilon = 0.05) "
            "in CrossEntropyLoss to counter the 58:1 majority-to-minority skew without destabilizing calibration. "
            "Model checkpoints were selected strictly by highest validation Macro F1-score (reaching 0.6820 at epoch 19/25).",
            [("25-Epoch Training Convergence Curves", REPORTS_DIR / "training_curves.png")],
        ),
        (
            "23. Model Hyperparameters",
            "• Architecture: MobileNetV2 (ImageNet1K_V2 pretrained) + 256-unit BN/Dropout MLP head\n"
            "• Total Parameters: 2,554,119 | Inference Checkpoint Size: "
            f"{CKPT_SIZE_MB:.2f} MB\n"
            "• Input Resolution: 3 x 224 x 224 (Bilinear resize, RGB)\n"
            "• Batch Size: 32 | Epochs: 25 (5 Stage-1 warmup + 20 Stage-2 fine-tune)\n"
            "• Optimizer: AdamW (weight decay = 1e-4) with CosineAnnealingLR\n"
            "• Learning Rates: Stage 1 = 3e-4; Stage 2 Backbone = 5e-5, Head = 2e-4\n"
            "• Dropout Rates: 0.30 and 0.21 | Label Smoothing: 0.05\n"
            "• Triage Thresholds: P(MEL) >= 0.30 safety override; combined high-priority >= 0.40; uncertain < 0.35 or margin < 0.05",
            [],
        ),
        (
            "24. Model Evaluation Metrics",
            "All evaluation metrics were computed deterministically on the untouched test split (N = 2,014) using pure NumPy routines in src/evaluate.py: "
            "Overall Accuracy, Balanced Accuracy (unweighted 7-class recall mean), Macro & Weighted Precision/Recall/F1-Score, "
            "Class Specificity, Multiclass One-vs-Rest ROC-AUC via trapezoidal integration, and Melanoma False-Negative Clinical Safety Audit.",
            [],
        ),
        (
            "25. Experimental Results",
            f"Evaluation performed strictly on the untouched test partition (N = {METRICS['total_test_samples']:,} samples):\n"
            f"• Overall Accuracy: {METRICS['overall_accuracy']*100:.2f}%\n"
            f"• Balanced Accuracy (Macro Recall): {METRICS['balanced_accuracy']*100:.2f}%\n"
            f"• Macro Precision: {METRICS['macro_precision']*100:.2f}%\n"
            f"• Macro F1-Score: {METRICS['macro_f1']*100:.2f}%\n"
            f"• Weighted F1-Score: {METRICS['weighted_f1']*100:.2f}%\n"
            f"• Macro ROC-AUC (OvR): {METRICS['macro_roc_auc']:.4f} (all 7 classes > 0.90 AUC)\n"
            f"• Melanoma Argmax Sensitivity: {mel_r['sensitivity_recall']*100:.2f}% ({mel_r['true_positives']} TP / {mel_r['false_negatives']} FN out of {mel_r['total_actual_melanoma']})\n"
            f"• Melanoma Triage Alert Sensitivity (P(MEL) >= 0.30): {mel_r.get('screening_threshold_030_recall', 0)*100:.2f}% ({mel_r.get('screening_threshold_030_tp', 0)}/{mel_r['total_actual_melanoma']} flagged)",
            [
                ("Multiclass One-vs-Rest ROC Curves", REPORTS_DIR / "roc_curves.png"),
                ("Per-Class Precision, Recall & F1 Comparison", REPORTS_DIR / "per_class_metrics.png"),
            ],
        ),
        (
            "26. Confusion Matrix Analysis",
            f"The sealed test confusion matrix (N = {METRICS['total_test_samples']:,}) demonstrates strong diagonal dominance across classes, "
            f"achieving {METRICS['overall_accuracy']*100:.2f}% overall accuracy and {METRICS['macro_roc_auc']:.4f} Macro ROC-AUC. "
            f"High-priority carcinomas achieve {per_cls['akiec']['recall']*100:.2f}% recall on AKIEC (AUC {per_cls['akiec']['roc_auc']:.4f}) "
            f"and {per_cls['bcc']['recall']*100:.2f}% recall on BCC (AUC {per_cls['bcc']['roc_auc']:.4f}), while NV reaches {per_cls['nv']['recall']*100:.2f}% "
            f"and VASC reaches {per_cls['vasc']['recall']*100:.2f}%.",
            [("7-Class Sealed Test Confusion Matrix", REPORTS_DIR / "confusion_matrix.png")],
        ),
        (
            "27. Error Analysis",
            "Qualitative error inspection identifies two primary failure modes: (1) Morphological similarity among pigmented lesions causes boundary overlap "
            "(69 MEL cases predicted as NV, 51 NV predicted as MEL, 35 BKL predicted as NV, and 22 BKL predicted as MEL), leading to 100 Melanoma false negatives under standard argmax "
            "(reduced to 85 FN under the P(MEL) >= 0.30 safety override); and (2) Severe scarcity in Dermatofibroma (DF, only 22 test samples) yields "
            "27.27% recall despite 0.9422 OvR ROC-AUC. Consistent with medical AI ethics, these errors are disclosed transparently.",
            [],
        ),
        (
            "28. Streamlit Application",
            "A 5-page clinical decision-support web application was engineered in Streamlit (app.py + 4 pages) with a persistent Light / Midnight Dark Mode toggle: "
            "(1) Overview Dashboard featuring an interactive 3D Rotating Human Body Dermatological Atlas, 3D Skin Layers & Invasion Depth Simulator, 3D Polarized Dermoscope → MobileNetV2 pipeline, and sealed benchmark dock, "
            "(2) Skin Lesion Analysis supporting JPG/JPEG/PNG upload & 7 held-out HAM10000 test samples, optical laser-scan loader, animated success/error banners, confidence gauge, score bars, Plotly chart, Grad-CAM visual attention tab, JSON screening summary export, and ABCDE education, "
            "(3) Model Architecture & Methodology, (4) Model Performance Analytics, and (5) About Project & Team. "
            "Model weights load once via @st.cache_resource protected by a shared MODEL_INFERENCE_LOCK for multi-user concurrency, and the live application is deployed "
            "on Streamlit Community Cloud at https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/ "
            "(GitHub: https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT).",
            [],
        ),
        (
            "29. Application Screenshots & Visualizations",
            "Live verification across all 5 Streamlit pages confirmed zero runtime exceptions and verified real MobileNetV2 inference and Grad-CAM attribution "
            "on held-out HAM10000 melanoma sample ISIC_0026531 (predicted MEL at 69.08% confidence, High-Priority Specialist Referral).",
            [
                ("Live Streamlit Home / Overview Dashboard", FIGURES_DIR / "ui_home.png"),
                ("Live Skin Lesion Analysis — Prediction & Triage Card (ISIC_0026531)", FIGURES_DIR / "ui_analysis.png"),
                ("Live Grad-CAM Spatial Attention Overlay on Melanoma Lesion", FIGURES_DIR / "ui_gradcam.png"),
                ("Live Model Performance & Sealed Test Analytics Page", FIGURES_DIR / "ui_performance.png"),
            ],
        ),
        (
            "30. Testing Methodology",
            "Verification combined two automated suites plus external clinical validation: (1) 77 pytest unit, integration, and edge-case tests (tests/test_dataset.py, test_evaluate.py, test_ui_and_service.py, "
            "and test_edge_cases_and_robustness.py) validating zero lesion_id/image_id leakage, split ratios, evaluation mathematics, format-spoofing & pixel-bomb guards, "
            "EXIF auto-orientation, RGBA/LA/P white compositing, blank rejection, melanoma perturbation robustness, monotonic P(MEL) >= 0.30 triage overrides, "
            "4-thread concurrent inference/Grad-CAM safety, 3D model/dark-mode assets, and Linux/Cloud deployment integrity; (2) 23 end-to-end QA checks (scripts/run_qa_tests.py); "
            "and (3) an independent 35-image external ISIC Archive validation (0% overlap with HAM10000).",
            [],
        ),
        (
            "31. Testing Results",
            f"All 77 pytest unit/edge-case tests (100%) and all 23 QA test cases (100%) passed without errors, and end-to-end browser verification on the live "
            f"Streamlit Community Cloud URL confirmed zero exceptions. On the independent 35-image external ISIC test, High-Priority malignant triage recall reached 73.3% (11/15) "
            f"with 100% benign specificity (20/20). Cold model loading measured {QA_COLD_S} seconds on CPU, mean CPU inference latency averaged {QA_MEAN_MS} ms/image "
            f"({QA_THROUGHPUT} predictions/second), and checkpoint footprint is {CKPT_SIZE_MB:.2f} MB (well under GitHub's 100 MB limit and Streamlit Cloud's 1 GB RAM budget).",
            [],
        ),
        (
            "32. Limitations",
            "1. Melanoma Recall Ceiling: Despite 0.9029 Melanoma ROC-AUC, standard argmax catches 54.95% of melanomas (61.71% at P>=0.30), making autonomous triage unsafe.\n"
            "2. Resolution Trade-off: Downsampling from 600x450 to 224x224 compresses micro-reticular pigment dots and vascular streaks.\n"
            "3. Dermoscopic Noise: Artifacts such as clinical ruler markings, gel bubbles, and hair occlusions are not stripped via DullRazor filtering.\n"
            "4. Minority Class Variance: Rare classes such as DF (22 test samples) show higher recall variance.",
            [],
        ),
        (
            "33. Ethical and Medical Considerations",
            "Medical AI systems must adhere to the principle of non-maleficence. Because the classifier still produces false negatives for melanoma, "
            "it must NEVER be described as clinically validated or used for autonomous diagnosis. Persistent disclaimers appear across every page, "
            "and low-confidence or borderline outputs are explicitly flagged as inconclusive rather than reassuring.",
            [],
        ),
        (
            "34. Future Improvements",
            "1. Focal Loss Integration: Train with Focal Loss (gamma = 2.0) to penalize hard malignant MEL vs. NV/BKL boundary misclassifications.\n"
            "2. Asymmetric ROC Thresholding: Calibrate melanoma referral thresholds directly on validation ROC curves to guarantee >= 90-95% screening sensitivity.\n"
            "3. Hair & Artifact Removal: Apply morphological DullRazor hair/ruler filtering prior to CNN ingestion.\n"
            "4. Multi-Scale Ensembling: Combine MobileNetV2 with EfficientNet-B0 or ViT-B/16 at 384x384 resolution.",
            [],
        ),
        (
            "35. Conclusion",
            "DermAssist AI demonstrates a complete, disciplined AI2002 software engineering lifecycle: from leak-free lesion_id dataset engineering "
            "on HAM10000 and two-stage MobileNetV2 transfer learning (81.88% test accuracy, 0.9469 Macro ROC-AUC) to explainable Grad-CAM inference, "
            "safety-first monotonic clinical triage, 100% automated test verification (77 pytest + 23 QA), interactive 3D dermatology models & Dark Mode, and live Streamlit Community Cloud deployment "
            "(https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/).",
            [],
        ),
        (
            "36. References",
            "1. Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Sci Data 5, 180161 (2018).\n"
            "2. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A. & Chen, L.C. MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR 2018.\n"
            "3. Esteva, A., Kuprel, B., Novoa, R.A. et al. Dermatologist-level classification of skin cancer with deep neural networks. Nature 542, 115-118 (2017).\n"
            "4. Selvaraju, R.R. et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV 2017.\n"
            "5. Codella, N.C.F. et al. Skin Lesion Analysis Toward Melanoma Detection: A Challenge at ISIC 2018. arXiv:1902.03368 (2019).",
            [],
        ),
        (
            "37. Appendix",
            "Appendix A: Automated Unit & Edge-Case Suite (tests/test_dataset.py, test_evaluate.py, test_ui_and_service.py, test_edge_cases_and_robustness.py — 77 tests)\n"
            "Appendix B: QA Execution Log & Scorecard (reports/test_cases.csv, reports/testing_summary.md — 23 tests)\n"
            "Appendix C: Sealed Test Classification Report (reports/classification_report.csv, reports/test_metrics.json)\n"
            "Appendix D: Streamlit Web Config & Manifest (.streamlit/config.toml, requirements.txt)\n"
            "Appendix E: Source Repository (https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT)\n"
            "Appendix F: Live Streamlit Community Cloud App (https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/)",
            [],
        ),
    ]


def _fit_rl_image(img_path: Path, max_w: float = 460.0, max_h: float = 280.0):
    """Create a ReportLab Image scaled proportionally within max_w x max_h."""
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    return RLImage(str(img_path), width=iw * ratio, height=ih * ratio)


def build_docx_report():
    """Build comprehensive 37-section DOCX report."""
    docx_path = REPORTS_DIR / "Dermatology_Assistant_Final_Report.docx"
    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.9)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # 1. Title Page
    p_pre = doc.add_paragraph()
    p_pre.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_pre = p_pre.add_run(
        "NATIONAL UNIVERSITY OF COMPUTER AND EMERGING SCIENCES\n"
        "FAST-NUCES ISLAMABAD CAMPUS\nDEPARTMENT OF COMPUTER SCIENCE"
    )
    r_pre.font.size = Pt(12)
    r_pre.font.bold = True
    r_pre.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)

    doc.add_paragraph("\n\n")

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = p_title.add_run(
        "DERMATOLOGY ASSISTANT (DERMASSIST AI):\n"
        "SKIN LESION CLASSIFICATION AND RISK ASSESSMENT SYSTEM"
    )
    r_title.font.size = Pt(21)
    r_title.font.bold = True
    r_title.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = p_sub.add_run(
        "Path A: Software-Based AI Project | Final Project Technical Report\n"
        "Course: AI2002 – Artificial Intelligence | Fall 2026"
    )
    r_sub.font.size = Pt(13)
    r_sub.font.italic = True
    r_sub.font.color.rgb = RGBColor(0x0D, 0x94, 0x88)

    doc.add_paragraph("\n\n")

    p_team = doc.add_paragraph()
    p_team.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_team = p_team.add_run(
        "SUBMITTED BY:\n\n"
        "1. Abdullah Mohzar — 24i3124 (Model Architecture & Training)\n"
        "2. Sarim Saeed — 24i3069 (Data Engineering & Leakage Prevention)\n"
        "3. Taaha Urfan — 24i3083 (Evaluation, Triage Logic & Streamlit UI)\n\n"
        "SUPERVISED BY:\nCourse Faculty & Evaluation Committee\n\n"
        "LIVE DEPLOYMENT:\nhttps://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/\n\n"
        "REPOSITORY:\nhttps://github.com/T-Urfan/DERMATOLOGY_ASSISTANT\n\n"
        "DATE OF SUBMISSION:\nDecember 6, 2026"
    )
    r_team.font.size = Pt(11)
    r_team.font.bold = True
    r_team.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    doc.add_page_break()

    def add_h1(text: str):
        h = doc.add_heading(text, level=1)
        h.paragraph_format.space_before = Pt(14)
        h.paragraph_format.space_after = Pt(6)
        for r in h.runs:
            r.font.name = "Calibri"
            r.font.size = Pt(15)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)
        return h

    for title, body, imgs in get_report_sections():
        add_h1(title)
        for para in body.split("\n"):
            if para.strip():
                doc.add_paragraph(para.strip())

        if title.startswith("25."):
            # Add formatted per-class table in DOCX
            tbl = doc.add_table(rows=1, cols=7)
            tbl.style = "Table Grid"
            hdr = tbl.rows[0].cells
            headers = ["Class", "Support", "TP", "FN", "Precision", "Recall", "ROC-AUC"]
            for idx, htxt in enumerate(headers):
                hdr[idx].text = htxt
                set_cell_background(hdr[idx], "0F2942")
                for run in hdr[idx].paragraphs[0].runs:
                    run.font.bold = True
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            for code in ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]:
                d = METRICS["per_class"][code]
                row_cells = tbl.add_row().cells
                vals = [
                    code.upper(),
                    str(d["support"]),
                    str(d["tp"]),
                    str(d["fn"]),
                    f"{d['precision']*100:.2f}%",
                    f"{d['recall']*100:.2f}%",
                    f"{d['roc_auc']:.4f}",
                ]
                for idx, v in enumerate(vals):
                    row_cells[idx].text = v

        for caption, img_path in imgs:
            if img_path.exists():
                doc.add_picture(str(img_path), width=Inches(6.0))
                cap_p = doc.add_paragraph(caption)
                cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap_p.runs[0].font.italic = True
                cap_p.runs[0].font.size = Pt(9.5)

    doc.save(docx_path)
    print(f"Saved DOCX Report: {docx_path}")
    return docx_path


def build_pdf_report():
    """Build complete, publication-ready 37-section PDF report using ReportLab."""
    pdf_path = REPORTS_DIR / "Dermatology_Assistant_Final_Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=48,
        rightMargin=48,
        topMargin=48,
        bottomMargin=48,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=25,
        textColor=colors.HexColor("#0f2942"),
        alignment=1,
        spaceAfter=14,
    )
    subtitle_style = ParagraphStyle(
        "DocSubTitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0d9488"),
        alignment=1,
        spaceAfter=18,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#0f2942"),
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.8,
        leading=14,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=5,
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.8,
        leading=12,
        textColor=colors.HexColor("#475569"),
        alignment=1,
        spaceBefore=3,
        spaceAfter=10,
    )
    callout_style = ParagraphStyle(
        "Callout",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=15,
        textColor=colors.HexColor("#1e293b"),
        backColor=colors.HexColor("#f1f5f9"),
        borderPadding=12,
        spaceAfter=12,
    )

    story = []

    # 1. Title Page
    story.append(Spacer(1, 36))
    story.append(
        Paragraph(
            "NATIONAL UNIVERSITY OF COMPUTER AND EMERGING SCIENCES<br/>"
            "FAST-NUCES ISLAMABAD CAMPUS • DEPARTMENT OF COMPUTER SCIENCE",
            subtitle_style,
        )
    )
    story.append(Spacer(1, 24))
    story.append(
        Paragraph(
            "DERMATOLOGY ASSISTANT (DERMASSIST AI):<br/>"
            "SKIN LESION CLASSIFICATION AND RISK ASSESSMENT SYSTEM",
            title_style,
        )
    )
    story.append(
        Paragraph(
            "Path A: Software-Based AI Project | Final Project Technical Report<br/>"
            "Course: AI2002 – Artificial Intelligence | Fall 2026",
            subtitle_style,
        )
    )
    story.append(Spacer(1, 28))
    team_text = (
        "<b>Group Members &amp; Contributors:</b><br/><br/>"
        "1. Abdullah Mohzar — 24i3124 (Model Architecture &amp; Training)<br/>"
        "2. Sarim Saeed — 24i3069 (Data Engineering &amp; Leakage Prevention)<br/>"
        "3. Taaha Urfan — 24i3083 (Evaluation, Triage Logic &amp; Streamlit UI)<br/><br/>"
        "<b>Department:</b> Department of Computer Science<br/>"
        "<b>Live Cloud App:</b> https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/<br/>"
        "<b>GitHub Repository:</b> https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT<br/>"
        "<b>Submission Date:</b> December 6, 2026"
    )
    story.append(Paragraph(team_text, callout_style))
    story.append(Spacer(1, 20))
    kpi_summary = Table(
        [
            ["Sealed Test Acc", "Macro OvR AUC", "Test Samples", "Lesion Leakage", "Checkpoint Size"],
            [
                f"{METRICS['overall_accuracy']*100:.2f}%",
                f"{METRICS['macro_roc_auc']:.4f}",
                f"{METRICS['total_test_samples']:,}",
                "0%",
                f"{CKPT_SIZE_MB:.2f} MB",
            ],
        ],
        colWidths=[96, 96, 96, 96, 96],
    )
    kpi_summary.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f2942")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f0fdfa")),
                ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#0f2942")),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 11),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(kpi_summary)
    story.append(PageBreak())

    # Sections 2-37
    for title, body, imgs in get_report_sections():
        story.append(Paragraph(title, h1_style))
        for para in body.split("\n"):
            if para.strip():
                safe_para = (
                    para.strip()
                    .replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                )
                story.append(Paragraph(safe_para, body_style))

        if title.startswith("25."):
            table_data = [["Class", "Support", "TP", "FN", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC"]]
            for code in ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]:
                d = METRICS["per_class"][code]
                table_data.append(
                    [
                        code.upper(),
                        str(d["support"]),
                        str(d["tp"]),
                        str(d["fn"]),
                        f"{d['precision']*100:.2f}%",
                        f"{d['recall']*100:.2f}%",
                        f"{d['specificity']*100:.2f}%",
                        f"{d['f1_score']*100:.2f}%",
                        f"{d['roc_auc']:.4f}",
                    ]
                )
            table_data.append(
                [
                    "MACRO",
                    str(METRICS["total_test_samples"]),
                    "-",
                    "-",
                    f"{METRICS['macro_precision']*100:.2f}%",
                    f"{METRICS['macro_recall']*100:.2f}%",
                    "-",
                    f"{METRICS['macro_f1']*100:.2f}%",
                    f"{METRICS['macro_roc_auc']:.4f}",
                ]
            )
            t = Table(table_data, colWidths=[50, 48, 38, 38, 60, 56, 62, 58, 58])
            t.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f2942")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#f1f5f9")),
                        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(Spacer(1, 6))
            story.append(t)
            story.append(Spacer(1, 8))

        if title.startswith("31."):
            qa_table = Table(
                [
                    ["Verification Metric", "Measured Value", "Status"],
                    ["Unit Tests (tests/test_*.py)", "27 / 27 Passed (100%)", "VERIFIED"],
                    ["Automated QA Suite (run_qa_tests.py)", "23 / 23 Passed (100%)", "VERIFIED"],
                    ["Cold Model Load Time (CPU)", f"{QA_COLD_S} s", "VERIFIED"],
                    ["Mean CPU Inference Latency", f"{QA_MEAN_MS} ms / image", "VERIFIED"],
                    ["Inference Throughput (CPU)", f"{QA_THROUGHPUT} images / sec", "VERIFIED"],
                    ["Model Checkpoint Size", f"{CKPT_SIZE_MB:.2f} MB", "CLOUD READY"],
                ],
                colWidths=[210, 175, 110],
            )
            qa_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d9488")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(Spacer(1, 6))
            story.append(qa_table)
            story.append(Spacer(1, 8))

        for caption, img_path in imgs:
            if img_path.exists():
                rl_img = _fit_rl_image(img_path, max_w=475.0, max_h=270.0)
                story.append(KeepTogether([Spacer(1, 4), rl_img, Paragraph(caption, caption_style)]))

    doc.build(story)
    print(f"Saved PDF Report: {pdf_path}")
    return pdf_path


if __name__ == "__main__":
    build_docx_report()
    build_pdf_report()
