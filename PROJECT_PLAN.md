# PROJECT PLAN
## Dermatology Assistant: Skin Lesion Classification and Risk Assessment System
**Course:** AI2002 – Artificial Intelligence, Fall 2026  
**Institution:** National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad Campus  
**Project Category:** Path A – Software-Based AI Project  
**Team Members:**  
1. **Abdullah Mohzar** (24i3124)  
2. **Sarim Saeed** (24i3069)  
3. **Taaha Urfan** (24i3083)  

---

## 1. Executive Summary & Objective

The objective of this project is to develop an end-to-end, clinically motivated, software-based artificial intelligence system capable of classifying dermatoscopic skin lesion images into seven diagnostic categories from the benchmark **HAM10000 (ISIC 2018)** dataset using deep transfer learning (**MobileNetV2**). The model is integrated into an interactive, user-facing **Streamlit** application designed to serve as an intelligent preliminary triage assistant.

The project strictly follows software engineering and machine learning rigor:
- Strict prevention of patient data leakage via **lesion-level grouping (`lesion_id`)**.
- Rigorous handling of severe class imbalance across the 7 diagnostic classes.
- Explicit evaluation on an **untouched test set** using multi-class metrics (Balanced Accuracy, Precision, Recall, Macro F1-score, Confusion Matrix, and ROC-AUC).
- A transparent, multi-level clinical risk assessment and referral triage mapping with prominent medical disclaimers.
- Complete rubric alignment targeting full marks (135/135) according to FAST-NUCES AI2002 Path A grading standards.

---

## 2. Team Work Breakdown Structure (WBS) & Role Assignment

| Member | Primary Role | Core Responsibilities |
| :--- | :--- | :--- |
| **Abdullah Mohzar** (24i3124) | Lead ML Engineer & Training Lead | Dataset acquisition, EDA, group-based train/val/test splitting (`lesion_id`), PyTorch Dataset & DataLoader pipeline, class weighting/focal loss, model training loop, checkpointing, and hyperparameter tuning. |
| **Sarim Saeed** (24i3069) | Deep Learning Specialist & Model Architect | MobileNetV2 architecture customization, transfer learning adaptation, evaluation framework (multi-class metrics, confusion matrices, ROC-AUC), error analysis, and quantitative validation. |
| **Taaha Urfan** (24i3083) | Software Engineer & Streamlit UI/UX Lead | Streamlit front-end development, inference engine integration, input validation & error handling, clinical risk scoring logic, visualization components, automated unit tests, and packaging. |

*Note: All three members collaborate on documentation, the comprehensive technical report, presentation slides, and live demonstration defense preparation.*

---

## 3. Project Phases & Milestones

```mermaid
flowchart TD
    P1["Phase 1: Foundation & Environment Setup<br/>(Days 1-2)"] --> P2["Phase 2: Dataset Acquisition & Leak-Free Splitting<br/>(Days 3-4)"]
    P2 --> P3["Phase 3: Model Architecture & Pipeline Design<br/>(Days 5-6)"]
    P3 --> P4["Phase 4: Training & Hyperparameter Tuning<br/>(Days 7-9)"]
    P4 --> P5["Phase 5: Evaluation & Error Analysis<br/>(Days 10-11)"]
    P5 --> P6["Phase 6: Streamlit UI & Clinical Triage Logic<br/>(Days 12-14)"]
    P6 --> P7["Phase 7: Testing, Edge Cases & Verification<br/>(Days 15-16)"]
    P7 --> P8["Phase 8: Project Deliverables, Report & Demo Prep<br/>(Days 17-18)"]
```

### Phase 1: Environment Setup & Project Foundation (Days 1–2)
- **Goal:** Establish a robust development environment, directory structure, dependency tracking, and baseline documentation.
- **Tasks:**
  - Initialize modular directory layout (`src/`, `data/`, `models/`, `app/`, `tests/`, `docs/`, `notebooks/`).
  - Create `requirements.txt` specifying compatible versions of PyTorch, torchvision, Streamlit, scikit-learn, pandas, matplotlib, seaborn, and pillow.
  - Set up configuration management (`src/config.py`) storing paths, model parameters, and medical risk thresholds.
  - Implement Git version control hygiene with an appropriate `.gitignore`.

### Phase 2: Dataset Acquisition, Ingestion, & Leak-Free Splitting (Days 3–4)
- **Goal:** Ingest the HAM10000 dataset, verify data integrity, conduct Exploratory Data Analysis (EDA), and establish guaranteed zero-leakage splits.
- **Tasks:**
  - Download HAM10000 dataset (Kaggle ISIC 2018 raw: metadata CSV + image directories).
  - Validate image file paths, check for corrupt images, and match `image_id` against CSV records.
  - **Data Leakage Mitigation:** Perform **Group-Based Partitioning** using `lesion_id` (via `GroupShuffleSplit` or custom hash partition). Multiple images of the same physical lesion must strictly reside in only ONE split (Train: ~70%, Validation: ~15%, Test: ~15%).
  - Conduct thorough EDA: class distributions, demographic distributions (age, sex, anatomical localization), and image dimensional consistency.
  - Persist immutable split index CSVs (`train_metadata.csv`, `val_metadata.csv`, `test_metadata.csv`).

### Phase 3: Model Architecture & Transfer Learning Design (Days 5–6)
- **Goal:** Construct a modular PyTorch architecture leveraging pretrained MobileNetV2.
- **Tasks:**
  - Initialize torchvision `mobilenet_v2(weights=MobileNetV2_Weights.DEFAULT)`.
  - Replace final classifier head: Dropout $\rightarrow$ Linear(1280, 256) $\rightarrow$ ReLU $\rightarrow$ Dropout $\rightarrow$ Linear(256, 7).
  - Implement two-stage transfer learning strategy:
    - *Stage 1 (Feature Extraction):* Freeze convolutional feature backbone, train only the classification head.
    - *Stage 2 (Fine-tuning):* Unfreeze top inverted residual blocks (stages 6 & 7) with a smaller learning rate (e.g., $1 \times 10^{-5}$) to adapt dermatoscopic feature representations.
  - Define exact data transformations matching ImageNet normalization ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$) with input resolution $224 \times 224$.
  - Implement training data augmentations (RandomHorizontalFlip, RandomVerticalFlip, RandomRotation(degrees=20), ColorJitter).

### Phase 4: Training Pipeline & Imbalance Management (Days 7–9)
- **Goal:** Execute reproducible, monitored training with genuine loss convergence and early stopping.
- **Tasks:**
  - Address severe class imbalance (NV accounts for ~67% of samples; DF and VASC < 2%):
    - Compute inverse class frequency weights or effective number of samples for `nn.CrossEntropyLoss(weight=class_weights)`.
    - Alternatively evaluate `WeightedRandomSampler` during DataLoader generation.
  - Implement training engine with AdamW optimizer, Cosine Annealing learning rate schedule, and gradient clipping.
  - Implement validation checkpointing saving `best_model.pth` based on validation Macro F1-score (not unweighted accuracy).
  - Log epoch losses, accuracy, macro precision, recall, and learning rate curves.

### Phase 5: Model Evaluation & Error Analysis (Days 10–11)
- **Goal:** Perform an honest, comprehensive evaluation on the unseen, untouched test set.
- **Tasks:**
  - Load `best_model.pth` and evaluate strictly on `test_metadata.csv`.
  - Calculate multi-class metrics: Balanced Accuracy, Cohen's Kappa, Macro & Weighted Precision, Recall, and F1-score.
  - Generate and export:
    - Normalized $7 \times 7$ Confusion Matrix (`confusion_matrix.png`).
    - One-vs-Rest ROC curves and Per-Class AUC scores (`roc_curves.png`).
    - Detailed Classification Report (`classification_report.json` & markdown table).
  - Conduct qualitative error analysis: identify common misclassifications (e.g., Melanocytic Nevus misclassified as Melanoma, or Actinic Keratosis confused with Squamous Cell Carcinoma).

### Phase 6: Streamlit Application & Clinical Triage Interface (Days 12–14)
- **Goal:** Build an intuitive, high-performance web interface fulfilling all rubric checkpoints.
- **Tasks:**
  - Design multi-tab UI layout:
    - **Tab 1: Clinical Inference & Triage:** Image upload, preview, real-time prediction, confidence gauge, probability distribution bar chart, risk assessment badge, and clinical recommendation.
    - **Tab 2: Model Performance & Transparency:** Pre-computed confusion matrix, ROC curves, class-wise F1-scores, and training history curves.
    - **Tab 3: Dataset & Lesion Explorer:** Information regarding the 7 classes, clinical manifestations, sample reference images, and HAM10000 demographic breakdown.
    - **Tab 4: About & Academic Compliance:** Project details, group members, university credentials, and mandatory medical disclaimers.
  - Map predicted diagnosis into a 3-tier clinical risk framework:
    - **High Risk (Urgent Dermatologist Consultation):** Melanoma (`mel`), Basal Cell Carcinoma (`bcc`).
    - **Medium / Pre-Malignant Risk (Clinical Monitoring & Biopsy):** Actinic Keratosis / Intraepithelial Carcinoma (`akiec`).
    - **Low / Benign Risk (Routine Observation):** Melanocytic Nevus (`nv`), Benign Keratosis (`bkl`), Dermatofibroma (`df`), Vascular Lesion (`vasc`).
  - Embed clear medical warning: *"This AI tool is designed for educational and decision-support demonstration purposes only and does NOT constitute a definitive medical diagnosis. Always consult a qualified board-certified dermatologist."*
  - Curate a set of sample test images from the test set for instant demonstration.

### Phase 7: Verification, QA Testing, & Edge-Case Handling (Days 15–16)
- **Goal:** Guarantee operational resilience and error handling.
- **Tasks:**
  - Implement input validation: check file format (PNG, JPG, JPEG), inspect image dimensions, verify non-blank / non-corrupt status, and warn if non-dermatoscopic images are uploaded.
  - Write automated tests (`pytest`) covering:
    - DataLoader batch shape, channel count, and transform normalization.
    - Group split verification asserting zero `lesion_id` overlap between train, val, and test.
    - Inference pipeline output dimensionality ($1 \times 7$) and sum of softmax probabilities ($\approx 1.0$).
    - UI graceful degradation upon null or corrupt file input.

### Phase 8: University Deliverables, Presentation & Demo Defense (Days 17–18)
- **Goal:** Finalize all required deliverables for GCR submission and defense.
- **Tasks:**
  - Finalize comprehensive Project Report (Problem statement, literature justification, methodology, pipeline diagram, dataset description, experiments, results, limitations, and future work).
  - Prepare presentation slide deck covering motivation, architecture, results, and live demo instructions.
  - Test multi-machine live execution (as rubric penalizes -20% if each group member cannot run the project in parallel during defense).
  - Package final submission zip archive.

---

## 4. Key Milestones & Course Deadlines

| Milestone / Deliverable | Target Date | Course Deadline / Status |
| :--- | :--- | :--- |
| Group & Path Trajectory Selection | Completed | 11 Oct 2026 |
| Dataset & Model Selection Approved | Completed | 25 Oct 2026 |
| Project Plan, Architecture & Workspace Setup | 26 Nov 2026 | In Progress |
| Dataset Ingestion & Group Split Verification | 28 Nov 2026 | Pre-training Milestone |
| Baseline Model Training & Hyperparameter Tuning | 30 Nov 2026 | Internal Milestone |
| Test Evaluation & Final Checkpoint Selection | 02 Dec 2026 | Internal Milestone |
| Streamlit Application & Triage UI Finalized | 04 Dec 2026 | Internal Milestone |
| Final Verification, Code Cleanup & Report Generation | 05 Dec 2026 | Pre-Submission Review |
| **Final Project Submission (Zip on GCR)** | **06 Dec 2026** | **Strict Deadline (Sunday)** |
| **Final Presentations & Live Demonstrations** | **07–09 Dec 2026** | **In-Person Defense** |

---

## 5. Risk Assessment & Mitigation Strategies

| Identified Risk | Severity | Mitigation Strategy |
| :--- | :--- | :--- |
| **Hardware Constraints (CPU-only Intel i5-8365U)** | High | 1. Use MobileNetV2 (efficient, lightweight ~3.5M parameters).<br>2. Freeze backbone layers and only train linear classification head during early iterations.<br>3. Use smaller input resolution ($224 \times 224$) and batch size (16 or 32).<br>4. Leverage free Kaggle/Google Colab GPU for training the full model, saving `best_model.pth` back into the repository for local CPU inference. |
| **Data Leakage across Lesion IDs** | Critical | Enforce strict `GroupShuffleSplit` on `lesion_id`. Assert programmatic disjoint check in tests before any training occurs. |
| **Severe Class Imbalance (`nv` dominance)** | High | Apply weighted CrossEntropyLoss using inverse class frequencies and evaluate Macro F1 / Balanced Accuracy rather than standard accuracy. |
| **Invalid Image Uploads in Streamlit** | Medium | Implement strict image validation filters (PIL integrity check, color variance check, minimum size thresholds) with graceful error notices. |
| **Multi-Laptop Demo Requirement (-20% penalty)** | High | Ensure self-contained repository with complete `requirements.txt` and cached model weights so all 3 members can run `streamlit run app/app.py` locally without internet reliance. |
