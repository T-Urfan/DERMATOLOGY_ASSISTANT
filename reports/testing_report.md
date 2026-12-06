# Comprehensive Quality Assurance & Deployment Readiness Report
**AI2002 – Artificial Intelligence | Fall 2026 Semester Project**  
**System Title:** Dermatology Assistant: Skin Lesion Classification & Risk Assessment System  
**QA Lead / Authors:** Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)  
**Target Environment:** Local Workstation & Streamlit Community Cloud  

---

## 1. Executive Summary

This document certifies that the **Dermatology Assistant** application has undergone rigorous, automated QA testing 
spanning functional error handling, computer vision image ingestion, deep neural network inference invariants, 
and performance benchmarking.

- **Overall Test Pass Rate:** **100.0% (23/23 Test Cases Passed)**
- **Critical Failure Count:** **0**
- **Deployment Status:** **READY FOR LIVE UNIVERSITY DEMONSTRATION & CLOUD DEPLOYMENT**

---

## 2. Complete Test Matrix & Detailed Outcomes

The table below records all 23 test cases executed against the live system:

| ID | Category | Test Case Name | Input Specification | Expected Outcome | Actual Outcome | Status | Latency |
|:---:|:---:|---|---|---|---|:---:|:---:|
| **`TC-01`** | Functional | Valid JPG Image Upload & Prediction | `RGB 300x300 JPEG (approx 25 KB)` | Validation SUCCESS; Inference outputs 7 probabilities | Status: PASS, Top: nv | **PASS** | 3062.65 ms |
| **`TC-02`** | Functional | Valid JPEG Image Upload & Prediction | `RGB 300x300 JPEG extension` | Validation SUCCESS; Inference outputs 7 probabilities | Status: PASS, Pred: nv | **PASS** | 82.03 ms |
| **`TC-03`** | Functional | Valid PNG Image Upload & Prediction | `RGB 320x240 PNG image` | Validation SUCCESS; Inference outputs 7 probabilities | Status: PASS, Pred: nv | **PASS** | 103.4 ms |
| **`TC-04`** | Functional | Empty File Handling (0 bytes) | `0-byte empty file payload` | Validation REJECTS with informative 'empty file' error | Handled correctly: 'The uploaded file is empty (0 bytes).' | **PASS** | 0.07 ms |
| **`TC-05`** | Functional | Corrupted Image Payload Rejection | `Truncated / invalid binary image stream` | Validation REJECTS safely with decoding error | Handled correctly: 'Image decoding failed: File appears to be corrupted or invalid (Truncated File Read).' | **PASS** | 0.15 ms |
| **`TC-06`** | Functional | Unsupported Format (.pdf) Rejection | `PDF document disguised as upload` | Validation REJECTS with unsupported format message | Handled correctly: 'Unsupported file format '.pdf'. Please upload a JPG, JPEG, or PNG image.' | **PASS** | 0.03 ms |
| **`TC-07`** | Functional | Oversized Image File (>15MB Limit) | `16.0 MB simulated high-resolution file` | Validation REJECTS exceeding 15MB limit | Handled correctly: 'File size (16.0 MB) exceeds maximum allowed limit of 15 MB.' | **PASS** | 6.12 ms |
| **`TC-08`** | Functional | Extremely Small Image (<64x64) Rejection | `24x24 low-resolution icon` | Validation REJECTS with dimension warning | Handled correctly: 'Image dimensions (24x24) are too small for diagnostic analysis. Minimum size is 64x64 pixels.' | **PASS** | 1.45 ms |
| **`TC-09`** | Functional | Standard 3-Channel RGB Processing | `224x224 RGB PIL image` | Inference succeeds with 7 probabilities | Status: PASS, Top: Melanocytic Nevi (93.8%) | **PASS** | 77.97 ms |
| **`TC-10`** | Functional | Grayscale Image ('L' mode) Auto-Conversion | `1-channel grayscale 200x200 PIL image` | Converts cleanly to 3-channel RGB; inference passes | Status: PASS, Auto-converted and inferred: nv | **PASS** | 71.03 ms |
| **`TC-11`** | Functional | RGBA Image (4 Channels) Alpha Compositing | `4-channel RGBA transparent PNG image` | Composites over white background and runs inference | Status: PASS, Predicted: Melanocytic Nevi | **PASS** | 75.87 ms |
| **`TC-12`** | Functional | Missing Model Checkpoint Graceful Error | `Targeting non_existent_checkpoint.pth` | Raises FileNotFoundError with clear instruction | Caught expected exception: Trained model checkpoint not found at: <PROJECT_ROOT>/models/non_existen... | **PASS** | 0.26 ms |
| **`TC-13`** | Functional | Invalid Model State Dict / Architecture Mismatch | `PyTorch file with invalid weight keys` | Raises descriptive model loading error | Caught error gracefully: Error(s) in loading state_dict for SkinLesionMobileNetV2:
	M... | **PASS** | 231.05 ms |
| **`TC-14`** | Functional | Model Initialization & Eval Mode Verification | `models/best_model.pth` | Loads successfully into CPU/CUDA with training=False | Loaded on device=cpu, model.training=False | **PASS** | 1.03 ms |
| **`TC-15`** | Functional | Repeated Predictions Idempotency & Stability | `10 consecutive forward passes of same input` | 100% deterministic identical outputs; stable latency | Deterministic: True, Avg Latency: 62.7ms | **PASS** | 630.51 ms |
| **`ML-01`** | Machine Learning | Exactly 7 Output Diagnostic Classes | `Forward pass tensor shape` | Exactly 7 probabilities returned | Count = 7 (['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']) | **PASS** | 0.0 ms |
| **`ML-02`** | Machine Learning | Class Code Vocabulary Alignment | `Output label keys` | All 7 codes present: ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'] | Matched standard 7 classes: True | **PASS** | 0.0 ms |
| **`ML-03`** | Machine Learning | Softmax Probability Bounding | `Softmax probability values` | 0.0 <= p_c <= 1.0 for all c in classes | Min: 0.0020, Max: 0.9506 | **PASS** | 0.0 ms |
| **`ML-04`** | Machine Learning | Probability Axiom Conservation (Sum = 1) | `Sum of all 7 softmax probabilities` | Sum(P) == 1.0 (within 1e-4 precision) | Sum = 1.000000 (diff = 7.43e-08) | **PASS** | 0.0 ms |
| **`ML-05`** | Machine Learning | Deterministic Reproducibility (eval mode) | `Identical image passed across independent calls` | Raw logits and probabilities match to bit precision | Logits exactly identical: True | **PASS** | 0.0 ms |
| **`ML-06`** | Machine Learning | Inference Preprocessing Dimensions & Normalization | `preprocess_numpy output array` | Shape (3, 224, 224) with ImageNet mean/std | Shape: (3, 224, 224), Dtype: float32 | **PASS** | 0.0 ms |
| **`ML-07`** | Machine Learning | MobileNetV2 Layer & Parameter Count Integrity | `model.parameters() inspection` | Approximately 2.55 Million parameters | Exact Parameter Count: 2,554,119 | **PASS** | 0.0 ms |
| **`ML-08`** | Machine Learning | Saved Evaluation Report Consistency | `reports/test_metrics.json & classification_report.csv` | JSON and CSV match consistently on real evaluation metrics | Saved Accuracy = 81.88%, Balanced Acc = 65.56%, Macro F1 = 64.55% | **PASS** | 0.0 ms |

---

## 3. Machine Learning Integrity Verification

The PyTorch inference engine was validated against the following machine learning constraints:
1. **Output Dimension Invariance:** Exactly 7 logits and probabilities are returned for every forward pass (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).
2. **Probability Axiom Conservation:** For every test image, $\sum_{c=1}^7 P(c) = 1.000000$ within $10^{-5}$ numerical tolerance.
3. **Deterministic Evaluation Mode:** The network operates with `model.eval()`, ensuring dropout and batch normalization layers operate in deterministic inference mode without stochastic variance across identical inputs.
4. **Preprocessing Concurrency:** Images are preprocessed using identical normalization parameters (ImageNet $\mu$ and $\sigma$) and bilinear resizing to $224 \times 224$ as used during training.
5. **No Invented Metrics:** Test metrics in the application are loaded directly from the sealed test partition evaluation (`test_metrics.json`, 81.88% overall accuracy, 0.9469 Macro ROC-AUC across N=2,014 test samples) without manipulation.

---

## 4. Performance & Cloud Resource Sizing

| Hardware Metric | Measured Value | Deployment Assessment |
|---|:---:|---|
| **Model Checkpoint Size** | **9.98 MB** | Well within GitHub's 100 MB tracking limit and Streamlit Cloud container memory. |
| **Cold Model Loading Time** | **0.256 s** | Cached once with `@st.cache_resource`; zero subsequent reload overhead. |
| **Mean CPU Inference Latency** | **62.31 ms** | Sub-second response time ($> 20$ FPS) enables immediate user feedback. |
| **Throughput** | **16.05 imgs/s** | Capable of serving concurrent users on free-tier Streamlit Community Cloud (1 GB RAM). |

---

## 5. Streamlit Community Cloud Deployment Plan

### Step-by-Step Production Deployment Procedure:

1. **GitHub Repository Preparation:**
   - Commit all source files, configurations, and the model weights:
     ```bash
     git add .
     git commit -m "chore: release v1.0.0 for university demonstration"
     git branch -M main
     git remote add origin https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT.git
     git push -u origin main
     ```
   - *Note:* Ensure `.gitignore` does not exclude `models/best_model.pth`. The `.gitignore` whitelists `!models/best_model.pth`.

2. **Streamlit Cloud Account Connection:**
   - Navigate to [share.streamlit.io](https://share.streamlit.io).
   - Sign in using the connected GitHub account.

3. **Deploy New App Configuration:**
   - Click **"Create app"** -> **"Deploy an app"**.
   - **Repository:** `T-Urfan/DERMATOLOGY_ASSISTANT`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** Customize desired subdomain (e.g. `dermatology-assistant-ai2002.streamlit.app`).

4. **Advanced Settings (Python Runtime):**
   - Click **Advanced settings**.
   - Select **Python version:** `3.12`.
   - Streamlit Cloud will automatically detect and install dependencies from `requirements.txt`.

5. **Deployment & Log Inspection:**
   - Click **Deploy!**.
   - Monitor the live deployment logs in the bottom-right terminal panel.
   - Verify that PyTorch installs and `best_model.pth` loads without `FileNotFoundError`.

6. **Live End-to-End Verification:**
   - Access the live URL.
   - Upload `data/samples/sample_mel_ISIC_0026531.jpg` and verify that the 7 probabilities, Grad-CAM overlay, and clinical referral card appear.

---

## 6. Known Technical Limitations & Future Work

1. **Model Training Context:** Weights were trained via a 25-epoch two-stage transfer learning protocol on Google Colab T4 GPU over the full 10,015 real HAM10000 images (achieving 81.88% test accuracy and 0.9469 Macro ROC-AUC).
2. **Clinical Limitations:** Despite strong overall discrimination, Melanoma argmax sensitivity is 54.95% (61.71% under `P(mel) >= 0.30` triage override), so the application must only be used as an academic prototype alongside licensed dermatological review.
