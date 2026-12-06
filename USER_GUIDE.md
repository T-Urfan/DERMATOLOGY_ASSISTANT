# User Operation Guide
**Dermatology Assistant: Skin Lesion Classification and Risk Assessment System**  
**AI2002: Artificial Intelligence — Fall 2026 | FAST-NUCES Islamabad**  
**Authors:** Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)

---

## 1. Application Overview & Navigation

**DermAssist AI** provides an intuitive web-based interface for screening dermoscopic skin lesions. The application is organized into 5 pages accessible via the top navigation bar and left sidebar:

1. **Overview (`app.py`):** Executive summary, sealed benchmark telemetry dock, 3-step workflow explanation, supported categories, and mandatory medical disclaimer.
2. **Skin Analysis (`pages/1_🔬_Lesion_Analysis.py`):** Real-time image upload or held-out test sample loader, quality verification, PyTorch model prediction, Grad-CAM visual attention, and referral triage dashboard.
3. **Architecture (`pages/2_📘_Model_Information.py`):** Deep dive into MobileNetV2, two-stage transfer learning, HAM10000 preprocessing specs, and technical limitations.
4. **Performance (`pages/3_📊_Model_Performance.py`):** Sealed test-set benchmark metrics (`81.88%` acc, `0.9469` AUC), melanoma safety audit, confusion matrix, ROC curves, and training curves.
5. **About (`pages/4_ℹ️_About_Project.py`):** University course credentials, team member roles, runtime stack telemetry, and dataset citations.

---

## 2. How to Analyze a Skin Lesion

### Step 1: Navigate to Skin Analysis
Click **"Skin Analysis"** in the top navigation bar or **"Start Skin Analysis →"** on the Overview page.

### Step 2: Select or Upload an Image
You have two options:
- **Option A (`Upload Photo (JPG / PNG)` tab):** Drag and drop a dermoscopic photograph (JPG, JPEG, or PNG, min `64×64` px, max `15 MB`). Blank or corrupted files are rejected immediately.
- **Option B (`Real HAM10000 Test Samples` tab):** Choose a verified held-out HAM10000 test image (e.g., `MEL — Melanoma (ISIC_0026531)`) and click **"Load Sample Into Preview"**.

### Step 3: Verify Image Preview
The image appears in the right panel (**2. Image Preview & Quality Verification**) with dimensions, color mode, and validation confirmation.

### Step 4: Execute Analysis
Click **"Run Model Analysis →"**. Inference executes in ~62 ms on CPU and renders the full results dashboard.

---

## 3. Interpreting Results

The **Prediction Results & Assessment Guidance** dashboard presents:

### 1. Model Confidence Gauge & Referral Triage Card
- **High-Priority Referral (Red):** Predicted category is **Melanoma (`MEL`)**, **Basal Cell Carcinoma (`BCC`)**, or **Actinic Keratosis (`AKIEC`)**, OR the safety recall override triggers (`P(MEL) >= 30%` or combined `P(MEL+BCC+AKIEC) >= 40%`).  
  *Action:* Prompt face-to-face dermatologist consultation and dermoscopy/biopsy.
- **Non-Priority Pattern / Routine Review (Blue):** Predicted category is **Melanocytic Nevus (`NV`)**, **Benign Keratosis (`BKL`)**, **Dermatofibroma (`DF`)**, or **Vascular Lesion (`VASC`)** below safety thresholds.  
  *Action:* Continue ABCDE self-monitoring and seek routine clinical correlation.
- **Inconclusive / Low Confidence (Slate):** Top confidence `< 35%` or margin over runner-up `< 5%` (without triggering the `P(MEL) >= 30%` override).  
  *Action:* Result is uncertain and **never reassuring**; in-person dermatological review is advised.

### 2. Interactive Tabs
- **7-Class Confidence Scores:** Animated horizontal score bars, interactive Plotly chart with the 30% MEL triage cue marker, and full 7-class tabular breakdown.
- **Visual Attention (Grad-CAM):** Side-by-side comparison of the original photograph and Grad-CAM spatial heatmap from `backbone.features[-1]`.
- **Category Explanation & Next Steps:** Biological overview, recommended action, and ABCDE self-examination checklist.

---

## 4. Important Clinical Safeguards

> [!CAUTION]
> - **Never Treat AI Output as a Final Diagnosis:** This application is an academic prototype and decision-support tool. It cannot replace a formal histopathologic biopsy.
> - **The ABCDE Rule for Moles:** If a mole exhibits **A**symmetry, **B**order irregularity, **C**olor variation, **D**iameter $>6$ mm, or **E**volving changes, consult a physician regardless of the model's score.
