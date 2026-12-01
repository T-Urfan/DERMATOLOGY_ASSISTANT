# User Operation Guide
**Dermatology Assistant: Skin Lesion Classification and Risk Assessment System**  
**AI2002: Artificial Intelligence — Fall 2026 | FAST-NUCES Islamabad**  
**Authors:** Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)

---

## 1. Application Overview & Navigation

The **Dermatology Assistant** provides an intuitive, web-based interface for evaluating skin lesions. The application is organized into 5 primary pages accessible via the left sidebar:

1. **🏠 Home / Dashboard (`app.py`):** Executive overview, 3-step pipeline explanation, supported categories, and mandatory medical disclaimer.
2. **🔬 Skin Lesion Analysis (`pages/1_🔬_Lesion_Analysis.py`):** Real-time image upload, quality verification, PyTorch model prediction, and referral triage dashboard.
3. **📘 Model Architecture (`pages/2_📘_Model_Information.py`):** Deep dive into MobileNetV2, transfer learning, and dataset preprocessing specifications.
4. **📊 Model Evaluation (`pages/3_📊_Model_Performance.py`):** Real test-set benchmark metrics, confusion matrix, ROC curves, and clinical error analysis.
5. **ℹ️ About & Team (`pages/4_ℹ️_About_Project.py`):** University course credentials, team member roles, and dataset citations.

---

## 2. How to Analyze a Skin Lesion

### Step 1: Navigate to Skin Lesion Analysis
Click on **"🔬 Skin Lesion Analysis"** in the sidebar or click the **"👉 Start Skin Lesion Analysis"** button on the Home page.

### Step 2: Select or Upload an Image
You have two options:
- **Option A (File Upload):** Drag and drop a dermoscopic photograph (JPG, JPEG, or PNG, up to 15 MB).
- **Option B (Pre-Loaded Sample):** Switch to the **"🧪 Select Built-in Sample"** tab, choose a representative sample (e.g., `sample_lesion_1.jpg`), and click **"Load Selected Sample Image"**.

### Step 3: Verify Image Preview
The image will display in the right panel with its dimensions and channel format. Verify that the lesion is centered, well-lit, and in focus.

### Step 4: Execute Analysis
Click the blue **"🔬 Analyze Lesion"** button. The spinner will indicate inference progress, completing in under 40 milliseconds on CPU.

---

## 3. Interpreting Results

The **Results Dashboard** presents four key components:

### 1. Clinical Referral Banner
- **🚨 High-Priority Referral (Red):** Predicted category is **Melanoma (`MEL`)**, **Basal Cell Carcinoma (`BCC`)**, or **Actinic Keratosis (`AKIEC`)**.  
  *Action:* Urgent, in-person consultation with a board-certified dermatologist for dermoscopic evaluation and prompt excisional biopsy.
- **📋 Routine Clinical Review (Teal):** Predicted category is **Melanocytic Nevus (`NV`)**, **Benign Keratosis (`BKL`)**, **Dermatofibroma (`DF`)**, or **Vascular Lesion (`VASC`)**.  
  *Action:* Continue standard ABCDE self-monitoring. Seek clinical review if rapid changes in color, border, or size occur.
- **⚠️ Inconclusive / Low Confidence (Amber):** The model's top confidence is below 35% or ambiguous across classes.  
  *Action:* The result is uncertain and **not reassuring**. A professional face-to-face examination is required.

### 2. Interactive Probability Chart
A horizontal bar chart illustrates the exact softmax probability distribution across all 7 classes. Bars are color-coded (Red for High-Priority categories, Teal for Routine categories).

### 3. Diagnostic Breakdown Table
A clean tabular view displaying the diagnostic code, full medical nomenclature, exact probability percentage, and referral tier.

### 4. Educational Context Expander
Click the expander to read detailed medical descriptions of the predicted neoplasm and the recommended clinical next steps.

---

## 4. Important Clinical Safeguards

> [!CAUTION]
> - **Never Treat AI Output as a Final Diagnosis:** This application is an educational prototype and decision-support tool. It cannot replace a formal histopathologic biopsy.
> - **The ABCDE Rule for Moles:** If a mole exhibits **A**symmetry, **B**order irregularity, **C**olor variation, **D**iameter $>6$ mm, or **E**volving changes, consult a physician regardless of the model's score.
