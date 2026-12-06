# REQUIREMENTS CHECKLIST & COMPLIANCE MATRIX
## AI2002: Artificial Intelligence – Fall 2026 Semester Project
### Dermatology Assistant: Skin Lesion Classification and Risk Assessment System
**Category:** Path A – Software-Based AI Project  
**Team Members:**  
- Abdullah Mohzar (24i3124)  
- Sarim Saeed (24i3069)  
- Taaha Urfan (24i3083)  

---

## 1. Rubric Evaluation Checkpoints Matrix (Total: 135 Marks)

| Rubric Criterion | Max Marks | Specific Assessment Checkpoint | Project Implementation Strategy | Compliance Status |
| :--- | :---: | :--- | :--- | :---: |
| **1. Problem Definition** | **6** | • Specific real-world problem (2)<br>• Identified user & practical need (2)<br>• Clear input, output & objectives (2) | Addresses skin cancer early triage; targets primary care physicians and tele-dermatology clinics; input is dermatoscope image, output is 7-class probability + risk tier. | Planned |
| **2. Dataset & Preprocessing** | **8** | • Dataset source & relevance (2)<br>• Feature/target understanding (2)<br>• Preprocessing implementation (2)<br>• Correct train/test split & leakage prevention (2) | HAM10000 benchmark dataset; 7 diagnostic classes documented; ImageNet normalization + augmentations; **zero-leakage `lesion_id` group splitting**. | Planned |
| **3. Algorithm Understanding** | **20** | • Explains algorithm working (5)<br>• Justifies algorithm selection for problem (5)<br>• Explains model parameters/architecture and input-output (10) | MobileNetV2 inverted residual blocks with linear bottlenecks; lightweight architecture for point-of-care clinical inference; transfer learning justification against training from scratch. | Planned |
| **4. Model Implementation** | **15** | • Complete ML pipeline (5)<br>• Correct model implementation & execution (5)<br>• Consistent preprocessing during inference (2)<br>• Actual model predictions, not hardcoded outputs (3) | PyTorch `nn.Module` with transfer learning head; training/eval script with genuine weights; shared torchvision transform pipeline for both training and inference; dynamic softmax output. | Planned |
| **5. Model Evaluation** | **12** | • Appropriate evaluation metrics (3)<br>• Evaluation on unseen test data (3)<br>• Quantitative results/visualizations (3)<br>• Error analysis & result interpretation (3) | Macro F1, Balanced Accuracy, Precision, Recall, ROC-AUC; strictly evaluated on untouched test split; normalized confusion matrix and ROC curves; clinical misclassification analysis. | Planned |
| **6. Streamlit Application** | **20** | • Useful application from user perspective / actual inference (10)<br>• Functional input interface (3)<br>• Correct result display (5)<br>• Input validation / error handling (2)<br>• Complete end-to-end workflow (5)<br>• Deployment readiness (Streamlit Community Cloud) (5) | Interactive UI with image uploader, test sample selector, category probabilities, risk gauge, Grad-CAM tab, robust image validation, and Cloud config. | Verified (Cloud URL pending final push) |
| **7. Testing & Reliability** | **12** | • Tests multiple representative inputs (3)<br>• Tests invalid/boundary cases (2)<br>• Provides testing evidence (5)<br>• Consistent outputs (2) | Curated sample suite covering all 7 classes; edge-case suite (blank images, corrupted files, small/oversized files); `27/27` `pytest` + `23/23` QA suite. | Verified |
| **8. Individual Viva** | **10** | • Explains algorithm & its role (3)<br>• Traces input through preprocessing & prediction (3)<br>• Answers technical questions (4) | Technical defense guide for each member covering forward pass, gradient flow, inverted residuals, Grad-CAM, and risk stratification. | Verified |
| **9. Live Modification** | **10** | • Independent coding ability<br>• Runtime modifications during demo | Clean modular code structure where functions and hyperparameter tweaks are intuitive and well-commented. | Verified |
| **10. Report, Code & Presentation** | **12** | • Complete report & methodology (3)<br>• Organized & runnable code (3)<br>• Technical presentation & results (5)<br>• Complete deliverables (1) | Complete 37-section DOCX + PDF reports, clear modular repository, 20-slide PPTX presentation, GCR-ready zip package. | Verified |
| **11. Overall Technical Demo** | **10** | • Successfully demonstrates actual working ML solution (5)<br>• Independently explains key implementation decisions (5) | Live Streamlit demonstration walking through diagnosis of malignant vs benign cases with confidence breakdown, Grad-CAM, and triage rationale. | Ready |
| **TOTAL** | **135** | | | **Target: 135/135** |

---

## 2. Mandatory Deduction Prevention Checklist

The course rubric outlines strict mark deductions for procedural non-compliance. Below is the mitigation checklist:

- [ ] **Submission Guidelines followed:** All required files zipped in a single `.zip` file, named per course naming conventions (Prevents **-2 marks**).
- [ ] **All Mandatory Deliverables included:** Source Code, Report, Presentation Slides, Evaluation Evidence (Prevents **-20% deduction**).
- [ ] **Application working live:** Streamlit app tested thoroughly on multiple machines (Prevents **-20% deduction**).
- [ ] **Use Case alignment:** Clinically grounded skin lesion classification and referral triage fulfilling course specifications (Prevents **-30% deduction**).
- [ ] **Scope justified:** Robust transfer learning pipeline with multi-class imbalance resolution and leak-free validation (Prevents **-30% deduction**).
- [ ] **Parallel multi-laptop execution:** Repository is completely portable so Abdullah, Sarim, and Taaha can each run the Streamlit app on their separate laptops simultaneously during defense (Prevents **-20% deduction**).

---

## 3. Mandatory Functional Requirements Checklist

| Requirement ID | Requirement Description | Implementation Details | Verified |
| :--- | :--- | :--- | :---: |
| **FR-01** | Streamlit Web Interface | Image uploader supporting JPG, JPEG, and PNG formats. | [ ] |
| **FR-02** | Consistent Preprocessing | Resize to $224 \times 224$, ToTensor(), ImageNet normalization ($\mu=[0.485, 0.456, 0.406]$, $\sigma=[0.229, 0.224, 0.225]$). | [ ] |
| **FR-03** | Genuine Trained MobileNetV2 | Saved model checkpoint (`models/best_model.pth`) loaded during inference; no fake predictions. | [ ] |
| **FR-04** | Seven HAM10000 Classes | AKIEC, BCC, BKL, DF, MEL, NV, VASC mapped to human-readable clinical names. | [ ] |
| **FR-05** | Predicted Category & Confidence | Display primary class name and confidence percentage. | [ ] |
| **FR-06** | Complete Probability Distribution | Interactive bar chart showing softmax probabilities across all 7 categories. | [ ] |
| **FR-07** | Preliminary Risk Assessment | Tri-level risk classification (High: MEL/BCC; Medium: AKIEC; Low: NV/BKL/DF/VASC) with clinical action advice. | [ ] |
| **FR-08** | Medical Disclaimers | Prominent, persistent medical disclaimer advising user of educational/demo nature. | [ ] |
| **FR-09** | Model Evaluation View | Dedicated tab displaying Confusion Matrix, ROC curves, and test metrics. | [ ] |
| **FR-10** | Dataset Information | Breakdown of HAM10000 dataset, class counts, and dermoscopy explanation. | [ ] |
| **FR-11** | Robust Error Handling | Clean handling of non-image files, corrupt images, blank/solid images, and unsupported dimensions. | [ ] |
| **FR-12** | Representative Sample Suite | Built-in sample images for one-click testing of each class. | [ ] |

---

## 4. Engineering & Code Quality Checklist

| Requirement ID | Engineering Standard | Verification Criteria | Verified |
| :--- | :--- | :--- | :---: |
| **EQ-01** | Modular Code Architecture | Clear separation of concerns: `src/` (logic), `app/` (UI), `models/` (weights), `tests/` (QA). | [ ] |
| **EQ-02** | Deep Learning Framework | Pure PyTorch and torchvision implementation. | [ ] |
| **EQ-03** | Data Leakage Prevention | Strict `GroupShuffleSplit` on `lesion_id` ensuring no patient overlap. | [ ] |
| **EQ-04** | Untouched Test Set | Separate `test_metadata.csv` never used in training or early stopping. | [ ] |
| **EQ-05** | Meaningful Naming & Comments | Clear docstrings, type hints, and PEP8 compliant variable names. | [ ] |
| **EQ-06** | Exception Handling | `try/except` blocks around file I/O, tensor conversions, and model inference. | [ ] |
| **EQ-07** | Absolute Honesty | Zero hardcoded predictions, zero fabricated metrics, authentic training logs only. | [ ] |
| **EQ-08** | Comprehensive Automated Tests | Unit tests verifying model forward pass, data transforms, and split disjointness. | [ ] |
