# Dermatology Assistant: Skin Lesion Classification and Risk Assessment System

[![Course: AI2002](https://img.shields.io/badge/Course-AI2002%20Artificial%20Intelligence-0f2942)](file:///E:/Data%20of%20D%20drive/Semester%205/AI/AI%20project)
[![Institution: FAST-NUCES](https://img.shields.io/badge/Institution-FAST--NUCES%20Islamabad-red)](file:///E:/Data%20of%20D%20drive/Semester%205/AI/AI%20project)
[![Category: Path A](https://img.shields.io/badge/Category-Path%20A%20Software%20AI-0d9488)](file:///E:/Data%20of%20D%20drive/Semester%205/AI/AI%20project)
[![Model: MobileNetV2](https://img.shields.io/badge/Model-MobileNetV2%20Transfer%20Learning-orange)](file:///E:/Data%20of%20D%20drive/Semester%205/AI/AI%20project)
[![UI: Streamlit](https://img.shields.io/badge/UI-Streamlit%201.67-FF4B4B)](file:///E:/Data%20of%20D%20drive/Semester%205/AI/AI%20project)
[![QA Tests: 23 Passed](https://img.shields.io/badge/QA%20Tests-23%2F23%20Passed%20(100%25)-brightgreen)](file:///E:/Data%20of%20D%20drive/Semester%205/AI/AI%20project/reports/testing_summary.md)

A deep-learning-powered clinical decision-support application developed for **AI2002: Artificial Intelligence (Semester Project – Fall 2026)** at the **National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad Campus**.

---

## 👥 Project Team & Contributors
- **Abdullah Mohzar** – `24i3124` (Lead ML Engineer • Model Architecture & Training)
- **Sarim Saeed** – `24i3069` (Deep Learning Specialist • Data Engineering & Leakage Prevention)
- **Taaha Urfan** – `24i3083` (Software Engineer • Evaluation, Triage Logic & Streamlit UI)

---

## 🔬 Project Overview & Key Features

Skin cancer, particularly malignant melanoma, is one of the most fatal yet curable malignancies when detected at an early localized stage. The **Dermatology Assistant** leverages transfer learning with **MobileNetV2** trained on the landmark **HAM10000** dataset to classify skin lesions into 7 diagnostic categories:
1. **AKIEC:** Actinic Keratoses and Intraepithelial Carcinoma (Pre-malignant)
2. **BCC:** Basal Cell Carcinoma (Malignant)
3. **BKL:** Benign Keratosis-like Lesions (Benign)
4. **DF:** Dermatofibroma (Benign)
5. **MEL:** Melanoma (Highly Malignant)
6. **NV:** Melanocytic Nevi (Common Moles - Benign)
7. **VASC:** Vascular Lesions (Benign)

### Key Capabilities:
- **Real-Time PyTorch Inference:** 29.46 ms average CPU latency (~34 predictions/second) via optimized MobileNetV2.
- **Transparent Referral Protocol:** Maps classifications into **High-Priority Referral** (`MEL`, `BCC`, `AKIEC`) vs. **Routine Care** (`NV`, `BKL`, `DF`, `VASC`), explicitly flagging low-confidence predictions as uncertain.
- **Strict Zero Data Leakage:** Grouped patient-level splitting on `lesion_id` ensures zero patient or lesion overlap across Train, Validation, and Test partitions.
- **Healthcare Design System:** Modern multi-page Streamlit web application with soft blue backgrounds, navy cards, teal accents, and interactive Plotly probability distributions.
- **Comprehensive QA Test Suite:** 23 automated test cases covering image format validation, corrupted inputs, RGBA compositing, mathematical invariants, and performance benchmarking (100% pass rate).

---

## 📁 Repository Directory Structure

```text
Dermatology_Assistant/
├── app.py                             # Main Streamlit web application entry point
├── requirements.txt                   # Deployment dependencies
├── .gitignore                         # Git tracking rules (whitelists best_model.pth)
├── README.md                          # Master project documentation
├── INSTALLATION_GUIDE.md              # Step-by-step local setup guide
├── USER_GUIDE.md                      # End-user application operation guide
├── MODEL_DOCUMENTATION.md             # MobileNetV2 architecture & training specifications
├── DATASET_DOCUMENTATION.md           # HAM10000 exploration, classes & leakage prevention
├── TESTING_REPORT.md                  # Complete QA test matrix & benchmark verification
├── VIVA_PREPARATION.md                # Comprehensive viva defense questions & answers
├── FINAL_COMPLIANCE_CHECKLIST.md      # AI2002 software category rubric audit matrix
│
├── .streamlit/
│   └── config.toml                    # Healthcare UI theme & server configuration
│
├── assets/
│   ├── style.css                      # Healthcare CSS design system
│   ├── system_architecture.png        # 4-layer system architecture diagram
│   ├── workflow.png                   # Diagnostic workflow diagram
│   └── data_pipeline.png              # Zero-leakage data processing diagram
│
├── data/
│   ├── processed/                     # Leak-free split CSVs (train, val, test metadata)
│   ├── raw/                           # Raw HAM10000 metadata
│   └── samples/                       # Built-in academic lesion test images
│
├── models/
│   ├── best_model.pth                 # Trained MobileNetV2 checkpoint (12.5 MB)
│   ├── class_mapping.json             # Diagnostic class nomenclature & index mapping
│   ├── model_config.json              # Architecture hyperparameters
│   └── preprocessing_config.json      # ImageNet normalization coefficients
│
├── pages/
│   ├── 1_🔬_Lesion_Analysis.py        # Live inference, upload & results dashboard
│   ├── 2_📘_Model_Information.py      # Architecture, transfer learning & dataset docs
│   ├── 3_📊_Model_Performance.py      # Real saved evaluation metrics & error analysis
│   └── 4_ℹ️_About_Project.py          # Academic credentials, team members & citations
│
├── reports/
│   ├── Dermatology_Assistant_Final_Report.docx # Complete 37-section final report (DOCX)
│   ├── Dermatology_Assistant_Final_Report.pdf  # Professional publication-ready report (PDF)
│   ├── Dermatology_Assistant_Presentation.pptx # 20-slide university defense presentation
│   ├── test_cases.csv                 # Detailed 23-test QA matrix CSV
│   ├── testing_summary.md             # Executive QA scorecard
│   ├── testing_report.md              # Detailed QA analysis report
│   ├── model_evaluation.md            # Sealed test partition evaluation analysis
│   ├── error_analysis.md              # Root cause failure mode diagnostics
│   ├── test_metrics.json              # Sealed test set quantitative metrics
│   ├── classification_report.csv      # Per-class precision, recall, and F1 CSV
│   └── *.png                          # Confusion matrix, ROC curves, training history
│
├── scripts/
│   ├── build_final_report.py          # Generates DOCX and PDF reports
│   ├── build_presentation.py          # Generates 20-slide PowerPoint presentation
│   ├── generate_diagrams.py           # Generates system architecture diagrams
│   ├── evaluate_model.py              # Test set evaluation CLI script
│   ├── run_qa_tests.py                # Automated 23-case QA testing script
│   ├── train_model.py                 # Two-stage PyTorch training CLI
│   └── prepare_dataset.py             # Grouped lesion_id dataset partitioner
│
├── src/
│   ├── config.py                      # Global constants, paths, and triage thresholds
│   ├── dataset.py                     # PyTorch HAM10000 Dataset & weighted loaders
│   ├── evaluate.py                    # Multi-class mathematical evaluation routines
│   ├── inference.py                   # Standalone inference & triage engine
│   ├── model.py                       # MobileNetV2 architecture with custom head
│   ├── prediction_service.py          # Cached Streamlit prediction service layer
│   ├── preprocessing.py               # Deterministic image preprocessing pipeline
│   ├── train.py                       # Two-stage transfer learning training engine
│   └── ui_components.py               # Streamlit healthcare UI components & Plotly charts
│
├── tests/
│   ├── test_evaluate.py               # Unit tests for evaluation mathematics (7 tests)
│   └── test_ui_and_service.py         # Unit tests for UI & prediction service (9 tests)
│
└── notebooks/
    ├── 01_dataset_exploration.ipynb   # Exploratory Data Analysis notebook
    └── 02_model_training.ipynb        # Two-stage model training notebook
```

---

## 🚀 Quick Start Guide

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/<YOUR_USERNAME>/Dermatology_Assistant.git
cd Dermatology_Assistant

# Create and activate Python virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### 2. Run the Streamlit Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 3. Run Automated QA Tests
```bash
python scripts/run_qa_tests.py
# Or run all unit tests via unittest:
python -m unittest discover tests
```

---

## 🧠 Model Training & Evaluation Commands

### Model Evaluation (Untouched Test Partition):
```bash
python scripts/evaluate_model.py --checkpoint models/best_model.pth --test_csv data/processed/test_metadata.csv
```

### Retrain Model (GPU Accelerated):
```bash
python scripts/train_model.py --epochs 30 --batch_size 32 --device cuda
```

---

## ☁️ Deployment Instructions (Streamlit Community Cloud)

1. Push this repository to your GitHub account (ensure `models/best_model.pth` is included).
2. Log in to [share.streamlit.io](https://share.streamlit.io).
3. Select your repository, branch `main`, and main file `app.py`.
4. Under **Advanced Settings**, select **Python 3.11** or **3.12**.
5. Click **Deploy!**

---

## ⚖️ Mandatory Medical Disclaimer

> **IMPORTANT CLINICAL NOTICE:**  
> This software is an academic engineering prototype developed under AI2002 (Artificial Intelligence) at FAST-NUCES. It is **NOT** an FDA-approved or CE-cleared medical device. Outputs generated by this system do not constitute a clinical diagnosis and must never replace physical examination and biopsy by a licensed dermatologist.
