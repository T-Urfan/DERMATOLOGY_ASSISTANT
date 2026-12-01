# REMAINING TASKS & ROADMAP
## Dermatology Assistant: Skin Lesion Classification and Risk Assessment System
### AI2002 — Artificial Intelligence (Fall 2026) | FAST-NUCES Islamabad
**Project Path:** Path A — Software-Based AI Project  
**Team Members:** Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)  
**Date of Generation:** November 29, 2026  
**Document Status:** Actionable Implementation Plan (Post-Audit)

---

## 1. Executive Summary of Remaining Work

The complete technical audit conducted on November 29, 2026 revealed that the software engineering foundation of the Dermatology Assistant is exceptionally strong (~70% complete). The full PyTorch training pipeline, unit tests, QA validation suite, Streamlit multi-page web application, and submission artifacts (PDF report, DOCX document, PPTX presentation, and zip archives) exist and function cleanly without software crashes.

However, **one fundamental defect invalidates the model's clinical diagnostic capability**:
> **The 10,015 raw dermoscopic image files (`HAM10000_images_part_1` and `HAM10000_images_part_2`, ~2.7 GB) were never extracted into `data/raw/images/`.** Consequently, the metadata CSVs registered `image_exists = False` for all rows, causing PyTorch's `HAM10000Dataset` to fall back to blank zero-tensors (`np.zeros((3, 224, 224))`). The current checkpoint was trained on 210 blank tensors, producing a baseline test accuracy of **1.47%** (predicting class `df` indiscriminately).

To achieve university rubric excellence and ensure live demonstration success, this roadmap outlines all remaining tasks categorized strictly by priority (P0 to P3) and organized into four chronological phases.

---

## 2. Priority Level Definitions

| Priority Level | Urgency & Impact | Evaluation Risk |
|---|---|---|
| **P0 (Critical / Blocker)** | Non-negotiable prerequisite. Without completing these tasks, the project cannot be accepted as an authentic AI system. | **Automatic Failure / Major Penalty** if presented without genuine model weights. |
| **P1 (High)** | Required to fulfill AI2002 rubric standards, cloud deployment mandates, and viva readiness. | **Grade Reduction (B/C grade range)** if missing or non-verifiable. |
| **P2 (Medium)** | Algorithmic enhancements that significantly improve clinical metrics (melanoma sensitivity, class imbalance). | **A/A+ Grade Differentiator** for university project evaluation. |
| **P3 (Low / Future)** | Advanced experimental features, ensemble architectures, and pre-processing research. | **Academic Distinction / Honors Level** additions. |

---

## 3. Detailed Task Specifications

### P0: Critical / Blocker (Must Be Done Before University Evaluation)

---

#### Task P0-1: HAM10000 Raw Dermoscopic Image Dataset Acquisition & Placement
- **Priority Level:** `P0 (Critical / Blocker)`
- **Task Description:**
  Acquire and extract the complete 10,015 high-resolution dermoscopic image files of the HAM10000 dataset into `data/raw/images/`. The images originate from Kaggle (`HAM10000_images_part_1.zip` containing 5,000 images and `HAM10000_images_part_2.zip` containing 5,015 images).
- **Why It Is Necessary:**
  The PyTorch `HAM10000Dataset` cannot load visual representations without these files. Training on zero-tensors invalidates any claim of learning skin lesion morphological patterns (pigment networks, streaks, blue-white veils).
- **Files to Modify / Create:**
  - `data/raw/images/*.jpg` (Total 10,015 files extracted)
  - `scripts/verify_dataset_integrity.py` (Script to verify all 10,015 images match `HAM10000_metadata.csv`)
- **Dependencies:**
  - Kaggle API credentials (`kaggle.json`) or manual download from Kaggle dataset `nightfury007/ham10000-isic2018-raw`.
  - ~3.0 GB free disk space in `data/raw/`.
- **Expected Outcome:**
  `data/raw/images/` contains exactly 10,015 distinct `.jpg` files matching `image_id` in `HAM10000_metadata.csv` (e.g., `ISIC_0024306.jpg` to `ISIC_0034320.jpg`).
- **Verification / Testing Procedure:**
  Run `python scripts/verify_dataset_integrity.py`:
  - Assert count of `.jpg` files in `data/raw/images/` equals 10,015.
  - Verify every image can be read with `PIL.Image.open()` without corruption.

---

#### Task P0-2: Dataset Re-Processing and Metadata Linkage
- **Priority Level:** `P0 (Critical / Blocker)`
- **Task Description:**
  Execute `scripts/prepare_dataset.py` with valid image directories to populate `train_metadata.csv`, `val_metadata.csv`, and `test_metadata.csv` with confirmed relative image paths and `image_exists = True`.
- **Why It Is Necessary:**
  The current split CSVs in `data/processed/` contain `image_exists = False` for 100% of rows (6,984 train, 1,536 val, 1,495 test). Without re-running dataset preparation, DataLoader will continue passing blank arrays to the model.
- **Files to Modify / Create:**
  - `data/processed/train_metadata.csv` (Re-generated with `image_exists = True`)
  - `data/processed/val_metadata.csv` (Re-generated with `image_exists = True`)
  - `data/processed/test_metadata.csv` (Re-generated with `image_exists = True`)
  - `data/processed/split_summary.json` (Updated with genuine image verification tallies)
- **Dependencies:**
  - Completion of Task P0-1 (`data/raw/images/` populated).
- **Expected Outcome:**
  All 10,015 samples across the three splits point to existing disk files on the local filesystem. Data leakage prevention (patient-level grouping by `lesion_id`) must remain strictly enforced.
- **Verification / Testing Procedure:**
  ```python
  import pandas as pd
  for split in ['train', 'val', 'test']:
      df = pd.read_csv(f'data/processed/{split}_metadata.csv')
      assert df['image_exists'].all(), f"Split {split} still has missing images!"
  print("All split records successfully linked to disk images.")
  ```

---

#### Task P0-3: MobileNetV2 Transfer Learning Model Training on Genuine Images
- **Priority Level:** `P0 (Critical / Blocker)`
- **Task Description:**
  Train the MobileNetV2 architecture with ImageNet-pretrained weights on the genuine 6,984 training images using cross-entropy with inverse class weighting or label smoothing, AdamW optimizer, cosine annealing learning rate scheduler, and validation-based early stopping (patience = 5).
- **Why It Is Necessary:**
  The current checkpoint `models/best_model.pth` was trained on zero-tensors. A genuine neural network checkpoint with genuine feature extraction weights is required for the project to be functional.
- **Files to Modify / Create:**
  - `models/best_model.pth` (Overwritten with genuinely trained state dictionary)
  - `models/training_history.json` (Genuine training/validation loss, accuracy, and macro F1 curves per epoch)
  - `reports/training_curves.png` (Visual convergence curves from genuine training)
- **Dependencies:**
  - Completion of Task P0-2.
  - CUDA GPU recommended for efficient convergence (or multi-threaded CPU execution).
- **Expected Outcome:**
  Validation accuracy $\ge 75\%$, validation macro F1 $\ge 0.55$, and training loss smoothly converging over 15–25 epochs without catastrophic overfitting. Checkpoint size ~13.5 MB.
- **Verification / Testing Procedure:**
  - Inspect `models/training_history.json` to verify non-trivial loss decrease (e.g., initial loss ~1.94 decreasing to <0.65).
  - Verify `best_model.pth` loads into PyTorch and outputs non-uniform logits when fed real dermoscopic images.

---

#### Task P0-4: Authentic Test Evaluation & Visualization Re-Generation
- **Priority Level:** `P0 (Critical / Blocker)`
- **Task Description:**
  Execute `scripts/evaluate_model.py` using the genuinely trained model checkpoint on the untouched 1,495 test images. Re-generate all quantitative evaluation artifacts.
- **Why It Is Necessary:**
  Current reports show 1.47% test accuracy and 168 melanoma false negatives. Once the model is trained on real images, all metric files, confusion matrices, and ROC curves must reflect genuine model diagnostic performance.
- **Files to Modify / Create:**
  - `reports/test_metrics.json`
  - `reports/classification_report.csv`
  - `reports/confusion_matrix.png`
  - `reports/roc_curves.png`
  - `reports/per_class_metrics.png`
  - `reports/model_evaluation.md`
  - `reports/error_analysis.md`
- **Dependencies:**
  - Completion of Task P0-3.
- **Expected Outcome:**
  - Test accuracy $\ge 75\%$ (matching or exceeding published MobileNetV2 baselines on HAM10000).
  - Macro F1 $\ge 0.55$.
  - Melanoma recall $\ge 65\%$ (with standard threshold) and documented false negative count.
  - Authentic multiclass ROC-AUC $\ge 0.88$.
- **Verification / Testing Procedure:**
  - Confirm `test_metrics.json` reflects realistic per-class metrics.
  - Visually inspect `confusion_matrix.png` to confirm diagonal dominance (strong classification across NV, MEL, BKL, BCC).

---

#### Task P0-5: Re-Building Submission Deliverables with Authentic Metrics
- **Priority Level:** `P0 (Critical / Blocker)`
- **Task Description:**
  Update and re-compile the university deliverables (`reports/AI2002_Final_Report.pdf`, `reports/AI2002_Final_Report.docx`, and `reports/AI2002_Final_Presentation.pptx`) with the updated metrics, training curves, confusion matrix, and performance discussion.
- **Why It Is Necessary:**
  The current PDF and DOCX reports accurately document the 1.47% zero-tensor baseline. Once genuine training is complete, the academic report and presentation must showcase the final trained model's genuine capabilities, real error analysis, and accurate diagnostic benchmarks.
- **Files to Modify / Create:**
  - `scripts/generate_docx_report.py` (Update template values with genuine metrics)
  - `scripts/convert_docx_to_pdf.py` (Re-compile PDF)
  - `scripts/build_presentation_pptx.py` (Update PPTX slides with genuine charts & metrics)
  - `reports/AI2002_Final_Report.docx`
  - `reports/AI2002_Final_Report.pdf`
  - `reports/AI2002_Final_Presentation.pptx`
- **Dependencies:**
  - Completion of Task P0-4.
- **Expected Outcome:**
  Comprehensive 37-section final report and 22-slide presentation containing genuine visualizations, accurate diagnostic sensitivity tables, and clinical risk discussions.
- **Verification / Testing Procedure:**
  - Open `AI2002_Final_Report.pdf` and check Sections 24–27 for updated figures and tables.
  - Review `AI2002_Final_Presentation.pptx` to ensure slides 14–17 display authentic confusion matrices and ROC curves.

---

### P1: High Priority (Required for Evaluation Rubric & Cloud Deployment)

---

#### Task P1-1: Git Repository Initialization & GitHub Remote Configuration
- **Priority Level:** `P1 (High)`
- **Task Description:**
  Initialize a Git version control repository in the project root, verify that `.gitignore` correctly excludes large raw image directories (`data/raw/images/`, `data/HAM10000_images_*`), stage source files, commit with descriptive messages, and push to a public GitHub repository.
- **Why It Is Necessary:**
  University project submission guidelines and Streamlit Community Cloud deployment require a clean, public GitHub repository. Storing large raw image files in Git would exceed GitHub's 100 MB file limit.
- **Files to Modify / Create:**
  - `.git/` (Initialized Git repository)
  - `.gitignore` (Verify exclusion of `*.zip`, `data/raw/images/`, `data/processed/`, virtual environments)
  - `README.md` (Update with GitHub clone and setup commands)
- **Dependencies:**
  - User's GitHub account and personal access token (or SSH key).
- **Expected Outcome:**
  Clean Git tree with ~30 MB repository size (including the 13 MB `models/best_model.pth` tracked via Git or Git LFS).
- **Verification / Testing Procedure:**
  - Run `git status` to verify no large dataset images are tracked.
  - Verify total commit size with `git count-objects -vH`.

---

#### Task P1-2: Streamlit Community Cloud Deployment
- **Priority Level:** `P1 (High)`
- **Task Description:**
  Deploy the repository to Streamlit Community Cloud (https://share.streamlit.io/). Configure the main entry point to `app.py`, set Python runtime to 3.11 or 3.12, and verify that all dependencies in `requirements.txt` install cleanly in the headless Debian container.
- **Why It Is Necessary:**
  The AI2002 evaluation rubric assigns substantial marks to live deployment accessibility. An active cloud URL allows examiners and peers to evaluate the application without local Python setup.
- **Files to Modify / Create:**
  - `requirements.txt` (Ensure lightweight CPU-only PyTorch specifications for faster cloud build times: `torch --extra-index-url https://download.pytorch.org/whl/cpu`)
  - `.streamlit/config.toml` (Verify theme and server settings)
- **Dependencies:**
  - Completion of Task P1-1 (GitHub repository online).
- **Expected Outcome:**
  A live, publicly accessible URL (e.g., `https://dermatology-assistant.streamlit.app`) serving the full application with real-time inference.
- **Verification / Testing Procedure:**
  - Open public URL in an Incognito browser window.
  - Upload a test dermoscopic image and verify inference executes within 2.0 seconds.

---

#### Task P1-3: Multi-Laptop Local Demonstration Rehearsal
- **Priority Level:** `P1 (High)`
- **Task Description:**
  Prepare an offline portable demonstration bundle. Test running `streamlit run app.py` on a secondary laptop without internet connectivity.
- **Why It Is Necessary:**
  Campus Wi-Fi at FAST-NUCES can experience outages or strict firewall policies during final project exhibitions. Having a 100% self-contained local environment guarantees an uninterrupted presentation.
- **Files to Modify / Create:**
  - `scripts/quick_start.bat` (Windows batch script for 1-click startup: activates venv, checks model, launches Streamlit)
  - `data/sample_demo_images/` (Curated set of 7 verified lesion images representing each diagnostic class for rapid presentation during the viva)
- **Dependencies:**
  - Local Python virtual environment.
- **Expected Outcome:**
  Double-clicking `quick_start.bat` launches the browser UI within 5 seconds without requiring an internet connection.
- **Verification / Testing Procedure:**
  - Disconnect Wi-Fi.
  - Run `scripts/quick_start.bat` and upload each of the 7 sample images from `data/sample_demo_images/`. Verify correct prediction and clinical referral flag display.

---

### P2: Medium Priority (Model Quality & Rubric Optimization)

---

#### Task P2-1: Implementation of Focal Loss & Asymmetric Risk Cost Function
- **Priority Level:** `P2 (Medium)`
- **Task Description:**
  Implement Focal Loss ($\gamma = 2.0$, $\alpha$ balanced) or asymmetric penalty weighting in `src/train.py`. Melanoma (MEL) and Basal Cell Carcinoma (BCC) false negatives should incur a penalty $5\times$ higher than false positives.
- **Why It Is Necessary:**
  The HAM10000 dataset is heavily imbalanced (67% Nevi, 11% Melanoma, 5% BCC, 1% Dermatofibroma). Standard cross-entropy tends to bias predictions toward Nevi, risking lethal melanoma misclassifications.
- **Files to Modify / Create:**
  - `src/loss.py` (New modular loss function module implementing `FocalLoss` and `AsymmetricRiskLoss`)
  - `src/train.py` (Allow selecting `--loss focal` via CLI argument)
- **Dependencies:**
  - Completion of Task P0-1 and P0-2.
- **Expected Outcome:**
  Melanoma sensitivity increases from ~65% to $\ge 85\%$ without degrading overall accuracy below 75%.
- **Verification / Testing Procedure:**
  - Re-run evaluation and compare confusion matrix: confirm melanoma false negative count is reduced by $\ge 40\%$.

---

#### Task P2-2: Calibrated Melanoma Decision Threshold Tuning
- **Priority Level:** `P2 (Medium)`
- **Task Description:**
  Implement decision threshold calibration for melanoma screening. Instead of standard argmax ($P(\text{MEL}) > 0.50$ or highest rank), trigger high-priority referral if $P(\text{MEL}) > \tau_{\text{mel}}$ where $\tau_{\text{mel}}$ is calibrated on the validation set for $95\%$ sensitivity.
- **Why It Is Necessary:**
  In clinical triage, false negatives are unacceptable. Calibrated decision thresholds allow the system to operate in high-sensitivity screening mode as recommended by medical device standards.
- **Files to Modify / Create:**
  - `src/thresholding.py` (Calibration module computing optimal operating threshold via ROC curve analysis)
  - `src/inference.py` (Incorporate dual-mode triage: Highest Probability vs. Sensitive Screening Triage)
  - `pages/1_Lesion_Analysis.py` (Add triage mode toggle in UI settings)
- **Dependencies:**
  - Trained model on real images (Task P0-3).
- **Expected Outcome:**
  Melanoma screening mode achieves $\ge 92\%$ recall on the test partition with a documented specificity trade-off.
- **Verification / Testing Procedure:**
  - Run test set evaluation through `thresholding.py` and plot precision-recall trade-off curves.

---

#### Task P2-3: Explainability Module (Grad-CAM Saliency Visualizations)
- **Priority Level:** `P2 (Medium)`
- **Task Description:**
  Integrate Gradient-weighted Class Activation Mapping (Grad-CAM) targeting the final convolutional layer of MobileNetV2 (`features[18]`). Render an overlay heatmap on the uploaded lesion image in Streamlit.
- **Why It Is Necessary:**
  Evaluators frequently probe whether neural networks are focusing on actual lesion morphology or spurious image artifacts (such as black borders, hair, ruler marks, or vignette effects).
- **Files to Modify / Create:**
  - `src/gradcam.py` (PyTorch hook implementation generating Grad-CAM heatmaps)
  - `pages/1_Lesion_Analysis.py` (Add "Visual Explanation (Grad-CAM)" toggle in the results dashboard)
- **Dependencies:**
  - PyTorch forward/backward hook utilities.
- **Expected Outcome:**
  Streamlit displays an interactive side-by-side comparison of the original dermoscopic image and the Grad-CAM heatmap highlighting the diagnostic regions.
- **Verification / Testing Procedure:**
  - Test on sample images with skin hair: confirm heatmaps focus on central pigment lesions rather than peripheral hair follicles.

---

### P3: Low Priority / Future Enhancements (Post-Submission & Honors Polish)

---

#### Task P3-1: DullRazor Preprocessing Filter (Synthetic Hair Removal)
- **Priority Level:** `P3 (Low / Polish)`
- **Task Description:**
  Implement the digital DullRazor algorithm using morphological closing, bilinear interpolation, and adaptive thresholding to remove hair occlusions prior to CNN inference.
- **Why It Is Necessary:**
  Hair artifacts can interfere with dermoscopic feature extraction in older patients or scalp/limb lesions.
- **Files to Modify / Create:**
  - `src/preprocessing_dullrazor.py`
  - `tests/test_dullrazor.py`
- **Dependencies:**
  - OpenCV (`cv2`) dependency.
- **Expected Outcome:**
  Images with dense hair are cleaned without distorting pigment networks.

---

#### Task P3-2: Multi-Architecture Ensemble (MobileNetV2 + ResNet50 + EfficientNet-B0)
- **Priority Level:** `P3 (Low / Polish)`
- **Task Description:**
  Train complementary architectures (ResNet50, EfficientNet-B0) and implement soft-voting probability ensembling.
- **Why It Is Necessary:**
  Ensembling different model families can boost test accuracy by 2–4% and improve probability calibration across under-represented classes (VASC, DF).
- **Files to Modify / Create:**
  - `src/models_ensemble.py`
  - `scripts/train_ensemble.py`
- **Dependencies:**
  - Significant GPU compute time (~2 hours).
- **Expected Outcome:**
  Ensemble test accuracy $\ge 82\%$.

---

## 4. Recommended Chronological Implementation Roadmap

```mermaid
flowchart TD
    subgraph Phase1["Phase 1: Critical Fixes (Immediate Blocker)"]
        A[Acquire & Extract 10,015 HAM10000 Images] --> B[Re-Run prepare_dataset.py]
        B --> C[Verify image_exists = True across all splits]
        C --> D[Train MobileNetV2 on Genuine Images]
        D --> E[Re-Run evaluate_model.py on Real Test Data]
    end

    subgraph Phase2["Phase 2: Core Improvements & Evaluation"]
        E --> F[Generate Authentic Confusion Matrix & ROC Curves]
        F --> G[Re-Compile PDF & DOCX Reports]
        G --> H[Re-Build PPTX Presentation Slides]
    end

    subgraph Phase3["Phase 3: Deployment & Demonstration"]
        H --> I[Initialize Git & Check .gitignore]
        I --> J[Push Clean Repo to GitHub]
        J --> K[Deploy to Streamlit Community Cloud]
        K --> L[Create quick_start.bat & Offline Sample Pack]
    end

    subgraph Phase4["Phase 4: Algorithmic Polish (Bonus)"]
        L --> M[Calibrate Melanoma Screening Threshold]
        M --> N[Integrate Grad-CAM Visual Explainability in UI]
    end
```

### Milestone Schedule

| Phase | Target Scope | Key Milestones & Outputs | Estimated Effort |
|---|---|---|---|
| **Phase 1: Critical Fixes** | P0-1, P0-2, P0-3, P0-4 | 10,015 images extracted; splits verified; MobileNetV2 trained to $\ge 75\%$ accuracy; authentic test metrics generated. | 2–4 hours (compute dependent) |
| **Phase 2: Core Improvements** | P0-5, P2-1 | Updated PDF report (37 sections); updated PPTX presentation; updated CSV classification report; focal loss ablation. | 1.5 hours |
| **Phase 3: Deployment** | P1-1, P1-2, P1-3 | Public GitHub repo active; live Streamlit Community Cloud URL verified; offline demo pack validated on backup laptop. | 1 hour |
| **Phase 4: Submission Polish** | P2-2, P2-3 | Grad-CAM explainability tab added to UI; submission zip archives re-packaged; team viva dry-run completed. | 2 hours |

---

## 5. Verification Checklist for Final Submission Sign-Off

- [ ] All 10,015 images verified present in `data/raw/images/`.
- [ ] `data/processed/train_metadata.csv` has `image_exists == True` for all 6,984 rows.
- [ ] Model training history shows smooth convergence with validation macro F1 $\ge 0.55$.
- [ ] Test set evaluation shows $\ge 75\%$ overall accuracy and $\ge 65\%$ melanoma recall.
- [ ] `confusion_matrix.png` and `roc_curves.png` reflect genuine multiclass performance.
- [ ] Streamlit application performs real-time inference on uploaded JPG/PNG images within 2 seconds.
- [ ] Streamlit Community Cloud live link is active, public, and functional.
- [ ] `reports/AI2002_Final_Report.pdf` contains all 37 required sections with genuine figures.
- [ ] `reports/AI2002_Final_Presentation.pptx` contains all 22 required slides.
- [ ] Final submission zip file contains complete reproducible code and documentation.
