"""
Build 20-Slide University Defense Presentation for Dermatology Assistant.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
ASSETS_DIR = PROJECT_ROOT / "assets"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

with open(REPORTS_DIR / "test_metrics.json", "r", encoding="utf-8") as f:
    METRICS = json.load(f)

NAVY = RGBColor(15, 41, 66)          # #0f2942
TEAL = RGBColor(13, 148, 136)        # #0d9488
DARK_GRAY = RGBColor(30, 41, 59)     # #1e293b
LIGHT_GRAY = RGBColor(100, 116, 139) # #64748b
RED = RGBColor(220, 38, 38)


def create_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    def add_header(slide, title_text, category_text="AI2002 • DERMATOLOGY ASSISTANT"):
        cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.4))
        tf_c = cat_box.text_frame
        p_c = tf_c.paragraphs[0]
        p_c.text = category_text.upper()
        p_c.font.size = Pt(10)
        p_c.font.bold = True
        p_c.font.color.rgb = TEAL

        title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.7), Inches(11.7), Inches(0.8))
        tf_t = title_box.text_frame
        p_t = tf_t.paragraphs[0]
        p_t.text = title_text
        p_t.font.size = Pt(22)
        p_t.font.bold = True
        p_t.font.color.rgb = NAVY

    def add_bullets(tf, points, header_color=NAVY):
        for h, b in points:
            p = tf.add_paragraph()
            p.space_after = Pt(12)
            r1 = p.add_run()
            r1.text = f"• {h} "
            r1.font.bold = True
            r1.font.size = Pt(15)
            r1.font.color.rgb = header_color
            r2 = p.add_run()
            r2.text = f"{b}"
            r2.font.size = Pt(14)
            r2.font.color.rgb = DARK_GRAY

    # 1. Title Slide
    s1 = prs.slides.add_slide(blank_layout)
    tb1 = s1.shapes.add_textbox(Inches(1.0), Inches(1.5), Inches(11.3), Inches(4.5))
    tf1 = tb1.text_frame
    p1 = tf1.paragraphs[0]
    p1.text = "FAST-NUCES ISLAMABAD • DEPARTMENT OF COMPUTER SCIENCE\nAI2002: ARTIFICIAL INTELLIGENCE — FALL 2026"
    p1.font.size = Pt(13)
    p1.font.bold = True
    p1.font.color.rgb = TEAL

    p2 = tf1.add_paragraph()
    p2.text = "\nDermatology Assistant:\nSkin Lesion Classification and Risk Assessment System"
    p2.font.size = Pt(32)
    p2.font.bold = True
    p2.font.color.rgb = NAVY

    p3 = tf1.add_paragraph()
    p3.text = "\nPath A: Software-Based AI Project | MobileNetV2 Transfer Learning & Streamlit Application"
    p3.font.size = Pt(14)
    p3.font.italic = True
    p3.font.color.rgb = DARK_GRAY

    p4 = tf1.add_paragraph()
    p4.text = "\nPROJECT TEAM:\n1. Abdullah Mohzar (24i3124)   •   2. Sarim Saeed (24i3069)   •   3. Taaha Urfan (24i3083)"
    p4.font.size = Pt(13)
    p4.font.bold = True
    p4.font.color.rgb = NAVY

    # 2. Real-World Problem
    s2 = prs.slides.add_slide(blank_layout)
    add_header(s2, "The Real-World Healthcare Challenge")
    tb2 = s2.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    add_bullets(tb2.text_frame, [
        ("Surging Global Skin Cancer Burden:", "Over 5 million new cases treated annually worldwide, placing heavy strain on healthcare facilities."),
        ("Lethality of Cutaneous Melanoma:", "While accounting for only ~1% of skin cancers, melanoma causes the vast majority of skin cancer deaths."),
        ("The Primary Care Bottleneck:", "Non-specialist general practitioners demonstrate diagnostic concordance of only 50% to 65% on subtle lesions."),
        ("Dermatologist Scarcity:", "Specialized dermoscopy clinics have multi-month waitlists, allowing early malignancies to advance silently.")
    ])

    # 3. Motivation
    s3 = prs.slides.add_slide(blank_layout)
    add_header(s3, "Clinical & Engineering Motivation")
    tb3 = s3.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    add_bullets(tb3.text_frame, [
        ("The Curability Window:", "Local melanoma has a 5-year survival rate > 99%. Delayed diagnosis drops metastatic survival to 35%."),
        ("Computer Vision as an Equalizer:", "Deep neural networks can detect microscopic pigment network irregularities invisible to the naked eye."),
        ("Fast Edge Deployment:", "Lightweight architectures allow low-latency screening on inexpensive clinic hardware without expensive GPUs."),
        ("Preventing Unnecessary Biopsies:", "Triaging benign lesions reduces unnecessary surgical excisions and patient anxiety.")
    ])

    # 4. Proposed Solution
    s4 = prs.slides.add_slide(blank_layout)
    add_header(s4, "The Proposed Solution: Dermatology Assistant")
    tb4 = s4.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    add_bullets(tb4.text_frame, [
        ("End-to-End Decision Support:", "A software application ingesting dermoscopic photos and outputting 7 class probabilities in real-time."),
        ("MobileNetV2 Transfer Learning:", "Pretrained ImageNet weights adapted to HAM10000 skin lesions via a 2-stage training protocol."),
        ("Leak-Free Patient Grouping:", "Strict dataset splitting by patient lesion_id guarantees 100% genuine generalization testing."),
        ("Transparent Clinical Referral Triage:", "Categorizes lesions into High-Priority (MEL/BCC/AKIEC) vs. Routine, explicitly flagging uncertainty.")
    ], header_color=TEAL)

    # 5. Project Objectives
    s5 = prs.slides.add_slide(blank_layout)
    add_header(s5, "Project Objectives & Success Criteria")
    tb5 = s5.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    tf5 = tb5.text_frame
    objs = [
        "1. Curate and partition the 10,015-image HAM10000 dataset into leak-free lesion-grouped splits (6,678 / 1,323 / 2,014).",
        "2. Train and validate a MobileNetV2 architecture with custom dropout regularization and weighted cross-entropy.",
        "3. Evaluate all rubric metrics (Macro F1, Balanced Accuracy, OvR ROC-AUC, Confusion Matrix) on sealed test data.",
        "4. Develop an interactive, multi-page healthcare Streamlit web application with Plotly probability distributions.",
        "5. Conduct thorough automated QA testing covering edge cases, corrupted inputs, and CPU inference latency.",
        "6. Maintain 100% academic honesty by reporting authentic baseline numbers without data manipulation."
    ]
    for o in objs:
        p = tf5.add_paragraph()
        p.space_after = Pt(10)
        p.text = o
        p.font.size = Pt(14.5)
        p.font.color.rgb = DARK_GRAY

    # 6. Dataset Overview
    s6 = prs.slides.add_slide(blank_layout)
    add_header(s6, "Dataset Overview: The HAM10000 Benchmark")
    tb6 = s6.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(6.0), Inches(5.0))
    add_bullets(tb6.text_frame, [
        ("Total Images:", "10,015 high-resolution dermatoscopic photographs."),
        ("Unique Lesions:", "7,470 unique physical lesions (multiple angles/follow-ups)."),
        ("Origin:", "Medical University of Vienna & University of Queensland."),
        ("Confirmation Modalities:", "Histopathology (53.3%), Follow-up (37.0%), Consensus (9.0%)."),
        ("Patient Demographics:", "Ages 0 to 85; 54% male, 45% female; primary site: back & trunk.")
    ])
    dp_img = ASSETS_DIR / "data_pipeline.png"
    if dp_img.exists():
        s6.shapes.add_picture(str(dp_img), Inches(7.0), Inches(1.8), Inches(5.8), Inches(3.6))

    # 7. Seven Diagnostic Categories
    s7 = prs.slides.add_slide(blank_layout)
    add_header(s7, "The Seven Diagnostic Cutaneous Categories")
    tb7 = s7.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.2))
    classes_ppt = [
        ("MEL - Melanoma", "High Priority", "Malignant melanocytic neoplasm; high mortality; urgent surgical excision."),
        ("BCC - Basal Cell Carcinoma", "High Priority", "Most common skin cancer; slow growing; local tissue destruction."),
        ("AKIEC - Actinic Keratoses", "High Priority", "Pre-malignant squamous cell carcinoma in situ induced by UV radiation."),
        ("NV - Melanocytic Nevi", "Routine Care", "Benign common moles; represents 67% of HAM10000 population."),
        ("BKL - Benign Keratosis", "Routine Care", "Seborrheic keratoses and solar lentigines; completely benign."),
        ("DF - Dermatofibroma", "Routine Care", "Benign dermal fibrohistiocytic nodules with positive pinch sign."),
        ("VASC - Vascular Lesions", "Routine Care", "Cherry angiomas, angiokeratomas, and pyogenic granulomas.")
    ]
    for name, tier, desc in classes_ppt:
        p = tb7.text_frame.add_paragraph()
        p.space_after = Pt(8)
        r1 = p.add_run()
        r1.text = f"• {name} [{tier}]: "
        r1.font.bold = True
        r1.font.size = Pt(13)
        r1.font.color.rgb = RED if tier == "High Priority" else TEAL
        r2 = p.add_run()
        r2.text = f"{desc}"
        r2.font.size = Pt(12.5)
        r2.font.color.rgb = DARK_GRAY

    # 8. Data Preprocessing
    s8 = prs.slides.add_slide(blank_layout)
    add_header(s8, "Data Preprocessing & Quality Assurance Gate")
    tb8 = s8.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    add_bullets(tb8.text_frame, [
        ("Input Validation Gate:", "Decodes image, checks dimensions (min 64x64), verifies format (JPG/PNG), and filters blank frames."),
        ("RGBA Alpha Compositing:", "Transparent PNGs composited onto pure white background to avoid black edge artifacts."),
        ("Spatial Normalization:", "Bilinear interpolation downsampling to 224 x 224 pixels (3 channels)."),
        ("ImageNet Standardization:", "Channel-wise z-score scaling: Mean=[0.485, 0.456, 0.406], Std=[0.229, 0.224, 0.225]."),
        ("Training Augmentation:", "Random horizontal/vertical flips, rotations (±20°), and mild color jittering to prevent overfitting.")
    ])

    # 9. MobileNetV2 Architecture
    s9 = prs.slides.add_slide(blank_layout)
    add_header(s9, "Neural Network Architecture: MobileNetV2")
    tb9 = s9.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    add_bullets(tb9.text_frame, [
        ("Why MobileNetV2?", "Designed for edge devices; delivers high representational power with minimal memory and compute."),
        ("Depthwise Separable Convolutions:", "Splits standard 3x3 convolutions into depthwise and pointwise layers (8x-9x MAC reduction)."),
        ("Inverted Residual Blocks:", "Skip connections connect narrow bottleneck layers rather than wide representations, saving memory."),
        ("Linear Bottlenecks:", "Omits non-linear ReLU in narrow layers to preserve manifold expressiveness."),
        ("Parameter Sizing:", "Total model contains 2,554,119 parameters (9.98 MB inference checkpoint), ideal for web and cloud deployment.")
    ])

    # 10. Transfer Learning
    s10 = prs.slides.add_slide(blank_layout)
    add_header(s10, "Two-Stage Transfer Learning Protocol")
    tb10 = s10.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    add_bullets(tb10.text_frame, [
        ("Pretrained Knowledge:", "Initialized with ImageNet1K_V2 weights, retaining low-level edge, contour, and texture detectors."),
        ("Stage 1 - Classifier Head Warmup (Epochs 1–5):", "Backbone is 100% frozen. Gradients train only the custom 256-unit head (Dropout(0.3) -> Linear(1280,256) -> BN -> ReLU -> Dropout(0.21) -> Linear(256,7)) under AdamW (LR = 3e-4)."),
        ("Stage 2 - End-to-End Fine-Tuning (Epochs 6–25):", "Entire backbone unfrozen with differential AdamW rates (features = 5e-5, head = 2e-4) and cosine annealing to specialize filters on dermoscopic pigment and vascular patterns.")
    ], header_color=TEAL)

    # 11. Training Methodology
    s11 = prs.slides.add_slide(blank_layout)
    add_header(s11, "Model Training Methodology & Hyperparameters")
    tb11 = s11.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    add_bullets(tb11.text_frame, [
        ("Batch Size & Optimization:", "Batch size = 32 with AdamW optimizer (weight decay = 1e-4) across 25 epochs on NVIDIA T4 GPU."),
        ("Loss Function:", "Smoothed inverse-frequency Cross-Entropy Loss (sqrt weights) with label smoothing (0.05) to counter class skew."),
        ("Validation Checkpoint Tracking:", "Monitored validation Macro F1-score rather than raw accuracy to prevent majority nevus bias."),
        ("Early Stopping:", "Patience = 5 epochs on validation Macro F1 to safeguard against late-stage overfitting.")
    ])

    # 12. System Architecture
    s12 = prs.slides.add_slide(blank_layout)
    add_header(s12, "Decoupled 4-Layer System Architecture")
    arch_img = ASSETS_DIR / "system_architecture.png"
    if arch_img.exists():
        s12.shapes.add_picture(str(arch_img), Inches(1.2), Inches(1.8), Inches(11.0), Inches(5.2))

    # 13. Streamlit Interface
    s13 = prs.slides.add_slide(blank_layout)
    add_header(s13, "Healthcare Design System: Streamlit Web UI")
    tb13 = s13.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    add_bullets(tb13.text_frame, [
        ("Medical Technology Theme:", "Soft blue background (#f8fafc), navy cards (#0f2942), and teal accents (#0d9488)."),
        ("Multi-Page Navigation:", "1. Home Dashboard  •  2. Skin Lesion Analysis  •  3. Architecture  •  4. Evaluation  •  5. About"),
        ("Streamlit Resource Caching:", "Model loaded once via @st.cache_resource, paired with live Grad-CAM spatial attention & P(MEL)>=0.30 triage override."),
        ("Input Flexibility:", "Allows uploading JPG/PNG or selecting from pre-packaged academic lesion samples for instant testing.")
    ])

    # 14. Prediction Demonstration
    s14 = prs.slides.add_slide(blank_layout)
    add_header(s14, "Prediction Workflow & Referral Stratification")
    wf_img = ASSETS_DIR / "workflow.png"
    if wf_img.exists():
        s14.shapes.add_picture(str(wf_img), Inches(1.2), Inches(1.8), Inches(11.0), Inches(4.8))

    # 15. Quantitative Evaluation
    s15 = prs.slides.add_slide(blank_layout)
    add_header(s15, "Quantitative Evaluation on Sealed Test Set")
    tb15 = s15.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    add_bullets(tb15.text_frame, [
        ("Sealed Test Partition:", f"{METRICS['total_test_samples']:,} test samples evaluated with zero patient overlap."),
        ("Overall Accuracy:", f"{METRICS['overall_accuracy']*100:.2f}% (Weighted F1: {METRICS['weighted_f1']*100:.2f}%)."),
        ("Balanced Accuracy:", f"{METRICS['balanced_accuracy']*100:.2f}% (unweighted recall mean across all 7 classes)."),
        ("Macro F1-Score:", f"{METRICS['macro_f1']*100:.2f}% (harmonic mean across all 7 categories)."),
        ("Multiclass One-vs-Rest ROC-AUC:", f"{METRICS['macro_roc_auc']:.4f} (every class > 0.90 AUC)."),
        ("Scientific Integrity Compliance:", "All metrics generated directly from genuine GPU evaluation on untouched test split.")
    ])

    # 16. Confusion Matrix
    s16 = prs.slides.add_slide(blank_layout)
    add_header(s16, "Test Confusion Matrix Analysis")
    tb16 = s16.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(6.0), Inches(5.0))
    add_bullets(tb16.text_frame, [
        ("Strong Diagonal Dominance:", f"{METRICS['overall_accuracy']*100:.2f}% accuracy across N = {METRICS['total_test_samples']:,} sealed test images."),
        ("Carcinoma Sensitivity:", "AKIEC achieves 72.06% recall (AUC 0.980); BCC achieves 71.00% recall (AUC 0.970)."),
        ("Benign Discrimination:", "Melanocytic Nevi (NV) reaches 92.22% recall and Vascular (VASC) reaches 85.29% recall."),
        ("Remaining Overlap:", "Primary confusion occurs between visually similar pigmented lesions (MEL vs. NV and BKL).")
    ])
    cm_img = REPORTS_DIR / "confusion_matrix.png"
    if cm_img.exists():
        s16.shapes.add_picture(str(cm_img), Inches(7.0), Inches(1.8), Inches(5.5), Inches(5.0))

    # 17. Error Analysis & Melanoma Safety
    s17 = prs.slides.add_slide(blank_layout)
    add_header(s17, "Detailed Error Analysis & Melanoma Safety Audit")
    tb17 = s17.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    mel = METRICS["melanoma_risk_analysis"]
    add_bullets(tb17.text_frame, [
        ("Melanoma Test Cases:", f"{mel['total_actual_melanoma']} actual confirmed melanomas in the sealed test partition."),
        ("Melanoma True Positives:", f"{mel['true_positives']} TP / {mel['false_negatives']} FN under argmax ({mel['sensitivity_recall']*100:.2f}% recall, AUC {METRICS['per_class']['mel']['roc_auc']:.4f})."),
        ("Triage Threshold Recall (P>=0.30):", f"{mel.get('screening_threshold_030_tp', 0)}/{mel['total_actual_melanoma']} melanomas flagged ({mel.get('screening_threshold_030_recall', 0)*100:.2f}% screening sensitivity)."),
        ("Minority Scarcity (DF):", "Dermatofibroma (22 test samples) yields 27.27% recall despite 0.9422 AUC due to ~1.1% prevalence."),
        ("CRITICAL CLINICAL AUDIT VERDICT:", "The model cannot and must not be described as clinically validated or safe. Non-zero melanoma false negatives mandate dermatologist consultation for every case.")
    ], header_color=RED)

    # 18. Limitations
    s18 = prs.slides.add_slide(blank_layout)
    add_header(s18, "Current Technical Limitations")
    tb18 = s18.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    add_bullets(tb18.text_frame, [
        ("Melanoma False Negatives:", "100/222 melanomas missed at standard argmax (85 missed under P>=0.30 triage alert), preventing autonomous clinical use."),
        ("Severe Class Imbalance:", "Melanocytic Nevi comprise 67% of data vs. ~1.1% Dermatofibroma, lowering rare-class recall."),
        ("Resolution Downsampling:", "Downsampling 600x450 images to 224x224 discards microscopic pigment network reticulation."),
        ("Dermoscopic Noise Artifacts:", "Presence of skin hair, ruler markers, and air bubbles without automated artifact masking.")
    ])

    # 19. Future Improvements
    s19 = prs.slides.add_slide(blank_layout)
    add_header(s19, "Actionable Technical Improvement Roadmap")
    tb19 = s19.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    add_bullets(tb19.text_frame, [
        ("Focal Loss & Hard Mining:", "Adopt Focal Loss (gamma = 2.0) to penalize hard malignant MEL vs. NV/BKL boundary misclassifications."),
        ("Asymmetric Decision Thresholding:", "Calibrate melanoma referral threshold on validation ROC curves for >=95% screening recall."),
        ("DullRazor Hair Removal:", "Apply morphological hair/ruler occlusion filtering prior to MobileNetV2 inference."),
        ("Multi-Scale Ensembling:", "Combine MobileNetV2 with EfficientNet-B0 or a Vision Transformer (ViT-B/16) for global lesion context.")
    ], header_color=TEAL)

    # 20. Conclusion
    s20 = prs.slides.add_slide(blank_layout)
    add_header(s20, "Summary & Conclusion")
    tb20 = s20.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.3), Inches(5.0))
    tf20 = tb20.text_frame
    p_sum = tf20.paragraphs[0]
    p_sum.text = "Key Takeaways from the Dermatology Assistant Project:"
    p_sum.font.size = Pt(17)
    p_sum.font.bold = True
    p_sum.font.color.rgb = NAVY

    pts20 = [
        "✓ Demonstrated complete end-to-end AI engineering lifecycle from raw data to live cloud web app.",
        "✓ Enforced strict zero data leakage by grouping partitions on patient lesion_id (6,678 / 1,323 / 2,014).",
        "✓ Deployed live on Streamlit Cloud (~55 ms CPU latency, 9.98 MB model, 3D Dermatology Studio & Dark Mode).",
        "✓ Verified 100% pass rate across 77 pytest unit/edge-case tests & 23 automated QA test cases.",
        "✓ Live App: https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/",
        "✓ GitHub: https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT"
    ]
    for t in pts20:
        p = tf20.add_paragraph()
        p.space_after = Pt(8)
        p.text = t
        p.font.size = Pt(14)
        p.font.color.rgb = DARK_GRAY

    p_qa = tf20.add_paragraph()
    p_qa.text = "\nThank you! Ready for Live Demonstration & Questions."
    p_qa.font.size = Pt(18)
    p_qa.font.bold = True
    p_qa.font.color.rgb = TEAL

    out_pptx = REPORTS_DIR / "Dermatology_Assistant_Presentation.pptx"
    prs.save(out_pptx)
    print(f"Saved PPTX Presentation: {out_pptx}")
    return out_pptx


if __name__ == "__main__":
    create_presentation()
