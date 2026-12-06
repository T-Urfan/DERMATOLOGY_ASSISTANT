# Dermatology Assistant (`DermAssist AI`): Skin Lesion Classification and Risk Assessment System

[![Course: AI2002](https://img.shields.io/badge/Course-AI2002%20Artificial%20Intelligence-0f2942)](docs/AI_Project_Statement.pdf)
[![Institution: FAST-NUCES](https://img.shields.io/badge/Institution-FAST--NUCES%20Islamabad-red)](https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT)
[![Category: Path A](https://img.shields.io/badge/Category-Path%20A%20Software%20AI-0d9488)](docs/Rubrics_SoftwareCategory.pdf)
[![Model: MobileNetV2](https://img.shields.io/badge/Model-MobileNetV2%20Transfer%20Learning-orange)](MODEL_DOCUMENTATION.md)
[![UI: Streamlit](https://img.shields.io/badge/Live%20Demo-Streamlit%20Community%20Cloud-FF4B4B)](https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/)
[![Tests: 77 Pytest + 23 QA](https://img.shields.io/badge/Tests-77%20Pytest%20%2B%2023%20QA%20Passed-brightgreen)](reports/testing_summary.md)

A deep-learning-powered clinical decision-support application developed for **AI2002: Artificial Intelligence (Semester Project – Fall 2026)** at the **National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad Campus**.

- **Live Web Application (Streamlit Community Cloud):** [https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/](https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/)
- **GitHub Repository:** [https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT](https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT)

---

## Project Team & Contributors
- **Abdullah Mohzar** – `24i3124` (Lead ML Engineer • Model Architecture & Training)
- **Sarim Saeed** – `24i3069` (Deep Learning Specialist • Data Engineering & Leakage Prevention)
- **Taaha Urfan** – `24i3083` (Software Engineer • Evaluation, Triage Logic & Streamlit UI)

---

## Project Overview & Key Features

Skin cancer, particularly malignant melanoma, is one of the most fatal yet curable malignancies when detected at an early localized stage. **DermAssist AI** leverages two-stage transfer learning with **MobileNetV2** trained on the landmark **HAM10000** dataset to classify skin lesions across 7 diagnostic categories:
1. **AKIEC:** Actinic Keratoses and Intraepithelial Carcinoma (Pre-malignant)
2. **BCC:** Basal Cell Carcinoma (Malignant)
3. **BKL:** Benign Keratosis-like Lesions (Benign)
4. **DF:** Dermatofibroma (Benign)
5. **MEL:** Melanoma (Highly Malignant)
6. **NV:** Melanocytic Nevi (Common Moles - Benign)
7. **VASC:** Vascular Lesions (Benign)

### Key Capabilities:
- **Real-Time PyTorch Inference:** `55.02 ms` mean CPU latency (`18.17 predictions/second`) via lightweight `9.98 MB` MobileNetV2 (`2,554,119` parameters).
- **Interactive 3D Dermatology Studio & Midnight Dark Mode:** Zero-dependency 3D Rotating Human Body Atlas, 3D Skin Layers & Invasion Depth Simulator, 3D Polarized Dermoscope → MobileNetV2 pipeline, one-click Light/Dark mode toggle across all 5 pages, optical scan loader, and JSON screening summary export.
- **Grad-CAM Visual Explainability:** Highlights spatial regions in `backbone.features[-1]` driving each model prediction.
- **Transparent Referral Protocol:** Maps classifications into **High-Priority Referral** (`MEL`, `BCC`, `AKIEC`, plus `P(MEL) >= 0.30` and combined malignant `>= 0.40` safety overrides) vs. **Routine Care** (`NV`, `BKL`, `DF`, `VASC`), explicitly flagging low-confidence predictions (`< 35%` or margin `< 5%`) as uncertain.
- **Strict Zero Data Leakage:** Grouped patient-level splitting on `lesion_id` (`StratifiedGroupKFold`: `6,678` train / `1,323` val / `2,014` test) ensures zero lesion overlap across partitions.
- **Sealed Test Benchmark:** **81.88% test accuracy**, **65.56% balanced accuracy**, **64.55% Macro F1**, and **0.9469 Macro OvR ROC-AUC** (all 7 classes `> 0.90` AUC), plus external unseen ISIC validation (`73.3%` malignant recall, `100%` benign specificity on 35 non-HAM10000 images).
- **Comprehensive Automated Testing:** **77/77 unit & edge-case tests** (`pytest tests/`) and **23/23 automated QA checks** (`scripts/run_qa_tests.py`) passing at **100%**.

---

## Repository Directory Structure

```text
DERMATOLOGY_ASSISTANT/
├── app.py                                      # Main Streamlit web application entry point
├── requirements.txt                            # CPU-optimized deployment dependencies
├── .gitignore                                  # Git tracking rules (whitelists best_model.pth)
├── README.md                                   # Master project documentation
├── INSTALLATION_GUIDE.md                       # Step-by-step local setup guide
├── USER_GUIDE.md                               # End-user application operation guide
├── MODEL_DOCUMENTATION.md                      # MobileNetV2 architecture & training specs
├── DATASET_DOCUMENTATION.md                    # HAM10000 exploration, classes & zero-leakage splits
├── TESTING_REPORT.md                           # Complete QA test matrix & benchmark verification
├── VIVA_PREPARATION.md                         # Comprehensive viva defense questions & answers
├── FINAL_COMPLIANCE_CHECKLIST.md               # AI2002 software category rubric audit matrix
│
├── .streamlit/config.toml                      # Healthcare UI theme & server configuration
├── assets/                                     # CSS design system & architecture/pipeline diagrams
├── data/
│   ├── processed/                              # Leak-free split CSVs (6,678 / 1,323 / 2,014)
│   ├── raw/                                    # Raw HAM10000 metadata CSV
│   └── samples/                                # Held-out HAM10000 test images for instant demo
├── docs/                                       # Course statement, recommendations & software rubric
├── models/
│   ├── best_model.pth                          # Trained MobileNetV2 inference checkpoint (9.98 MB)
│   ├── class_mapping.json                      # Diagnostic class nomenclature & index mapping
│   ├── model_config.json                       # Architecture & training hyperparameters
│   └── preprocessing_config.json               # ImageNet normalization coefficients
├── pages/
│   ├── 1_🔬_Lesion_Analysis.py                 # Live inference, Grad-CAM & triage dashboard
│   ├── 2_📘_Model_Information.py               # Architecture, transfer learning & dataset docs
│   ├── 3_📊_Model_Performance.py               # Sealed test metrics, confusion matrix & error analysis
│   └── 4_ℹ️_About_Project.py                   # Academic credentials, team members & citations
├── reports/
│   ├── Dermatology_Assistant_Final_Report.docx # Complete 37-section final report (DOCX)
│   ├── Dermatology_Assistant_Final_Report.pdf  # Complete 37-section final report (PDF)
│   ├── Dermatology_Assistant_Presentation.pptx # 20-slide university defense presentation
│   ├── test_cases.csv                          # Detailed 23-test QA matrix CSV
│   ├── testing_summary.md                      # Executive QA scorecard
│   ├── testing_report.md                       # Detailed QA analysis report
│   ├── model_evaluation.md                     # Sealed test partition evaluation analysis
│   ├── error_analysis.md                       # Root cause failure mode diagnostics
│   ├── test_metrics.json                       # Sealed test set quantitative metrics
│   ├── classification_report.csv               # Per-class precision, recall, and F1 CSV
│   └── figures/                                # EDA charts & live Streamlit UI screenshots
├── scripts/                                    # Training, evaluation, QA, diagrams, report & ZIP builders
├── src/                                        # Core ML, preprocessing, inference & UI modules
├── tests/                                      # 77 automated pytest unit, edge-case & deployment tests
└── notebooks/                                  # EDA & Colab T4 GPU training notebooks
```

---

## Quick Start Guide

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT.git
cd DERMATOLOGY_ASSISTANT

# Create and activate Python virtual environment (Python 3.10 - 3.14)
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install required dependencies (uses CPU PyTorch wheels for fast install)
pip install -r requirements.txt
```

### 2. Run the Streamlit Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 3. Run Automated Tests & QA Verification
```bash
python -m pytest tests/ -v
python scripts/run_qa_tests.py
```

---

## Model Evaluation & Training Commands

### Model Evaluation (Untouched Test Partition, requires HAM10000 images on disk):
```bash
python scripts/evaluate_model.py --checkpoint models/best_model.pth --test_csv data/processed/test_metadata.csv
```

### Retrain Model (Two-Stage Protocol):
```bash
python scripts/train_model.py --epochs 25 --stage1_epochs 5 --stage2_epochs 20 --batch_size 32
```

---

## Live Deployment (Streamlit Community Cloud)

- **Live Deployed App:** [https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/](https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/) *(verified live end-to-end with zero exceptions: inference, Grad-CAM, JSON export, and interactive analytics)*

To redeploy from scratch:
1. Push this repository to GitHub (`https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT`, ensuring `models/best_model.pth` at `9.98 MB` is committed).
2. Log in to [share.streamlit.io](https://share.streamlit.io).
3. Select repository `T-Urfan/DERMATOLOGY_ASSISTANT`, branch `main`, and main file `app.py`.
4. Under **Advanced Settings**, select **Python 3.12**.
5. Click **Deploy!** (uses CPU PyTorch wheels from `requirements.txt` for fast container startup).

---

## Mandatory Medical Disclaimer

> **IMPORTANT CLINICAL NOTICE:**  
> This software is an academic engineering prototype developed under AI2002 (Artificial Intelligence) at FAST-NUCES. It is **NOT** an FDA-approved or CE-cleared medical device. Outputs generated by this system do not constitute a clinical diagnosis and must never replace physical examination and biopsy by a licensed dermatologist.
