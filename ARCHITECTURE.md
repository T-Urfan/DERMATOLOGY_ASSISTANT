# SYSTEM ARCHITECTURE SPECIFICATION
## Dermatology Assistant: Skin Lesion Classification and Risk Assessment System
**Course:** AI2002 – Artificial Intelligence, Fall 2026  
**System Type:** Medical AI Decision-Support Web Application (Path A)  
**Authors:** Abdullah Mohzar, Sarim Saeed, Taaha Urfan  

---

## 1. High-Level Architectural Overview

The system architecture follows a clean, decoupled **three-tier pattern**:
1. **Data & Pipeline Tier (`scripts/prepare_dataset.py`, `src/dataset.py`):** Responsible for raw data validation, leak-free grouped partitioning by `lesion_id`, reproducible PyTorch `Dataset` wrappers, and data augmentation.
2. **Model & Learning Tier (`src/model.py`, `src/train.py`, `src/evaluate.py`, `src/inference.py`):** Encapsulates the deep convolutional neural network (**MobileNetV2**), two-stage transfer learning classification head, smoothed weighted cross-entropy optimization, model checkpointing, evaluation engine, and inference runner.
3. **Presentation & Triage Tier (`app.py`, `pages/*.py`, `src/ui_components.py`, `src/prediction_service.py`):** A responsive 5-page Streamlit front-end providing user interactions, image validation, Grad-CAM visual attention, dynamic Plotly charts, clinical risk stratification, dataset documentation, and evaluation reporting.

```mermaid
flowchart TD
    subgraph Data_Tier["1. Data & Preprocessing Pipeline"]
        D1["Raw HAM10000 Dataset<br/>(Metadata CSV + Images)"] --> D2["StratifiedGroupKFold by lesion_id<br/>(Prevent Patient Leakage)"]
        D2 --> D3["Train Split (6,678 imgs)<br/>(Augmentation + Normalization)"]
        D2 --> D4["Validation Split (1,323 imgs)<br/>(Model Selection)"]
        D2 --> D5["Untouched Test Split (2,014 imgs)<br/>(Final Evaluation)"]
    end

    subgraph Model_Tier["2. Deep Learning Core (PyTorch)"]
        M1["MobileNetV2 Backbone<br/>(Pretrained ImageNet Weights)"] --> M2["Custom Classifier Head<br/>(Linear -> ReLU -> Dropout -> Linear 7)"]
        M2 --> M3["Loss: Weighted Cross-Entropy<br/>(Inverse Frequency Weights)"]
        M3 --> M4["Training Loop<br/>(AdamW + Cosine LR Scheduler)"]
        M4 --> M5["Checkpoint Storage<br/>(models/best_model.pth)"]
        M5 --> M6["Evaluation Engine<br/>(Confusion Matrix, F1, ROC-AUC)"]
    end

    subgraph App_Tier["3. Inference & Streamlit Application"]
        A1["User / Clinician Interface<br/>(Streamlit Web Application)"] --> A2["Image Ingestion & Quality Validation<br/>(Format, Channels, Non-blank Check)"]
        A2 --> A3["Inference Engine (PyTorch CPU/GPU)<br/>(Torchvision Transform Pipeline)"]
        M5 -.->|Weights Loaded| A3
        A3 --> A4["Softmax 7-Class Probabilities"]
        A4 --> A5["Clinical Risk & Referral Triage<br/>(High / Medium / Low Risk Mapping)"]
        A5 --> A6["Interactive Results Dashboard<br/>(Confidence Gauge, Probability Chart, Medical Disclaimer)"]
    end

    D3 --> M4
    D4 --> M4
    D5 --> M6
```

---

## 2. Data Pipeline & Leak-Free Grouping Mechanics

### 2.1 The HAM10000 Dataset & The Data Leakage Problem
The HAM10000 ("Human Against Machine with 10,000 training images") dataset contains 10,015 dermatoscopic images. However, it comprises only **7,470 unique lesions** identified by `lesion_id`. Many lesions have multiple dermatoscopic acquisitions captured from different angles, magnifications, or chronological follow-ups.

> [!CAUTION]
> If a standard random or stratified split is applied directly on `image_id`, multiple images of the **same patient lesion** will be split across train and test sets. The network would then memorize specific patient skin features, drastically inflating test accuracy while collapsing on unseen clinical patients.

### 2.2 Leak-Free Partitioning Algorithm
To guarantee strict statistical independence:
1. All unique `lesion_id`s are extracted alongside their primary diagnostic label (`dx`).
2. A **Group-Based Partitioning** (`StratifiedGroupKFold` on `lesion_id`) is performed:
   - **Training Set (6,678 images / 4,980 lesions):** Used exclusively for backpropagation and parameter updates.
   - **Validation Set (1,323 images / 995 lesions):** Used exclusively for epoch validation, learning rate scheduling, and checkpoint selection.
   - **Test Set (2,014 images / 1,495 lesions):** Sealed and untouched until final post-training evaluation.
3. A formal automated unit test verifies:
   $$\text{Train}_{\text{lesions}} \cap \text{Val}_{\text{lesions}} = \emptyset, \quad \text{Train}_{\text{lesions}} \cap \text{Test}_{\text{lesions}} = \emptyset, \quad \text{Val}_{\text{lesions}} \cap \text{Test}_{\text{lesions}} = \emptyset$$

### 2.3 Diagnostic Class Taxonomy
The system classifies images into the seven recognized HAM10000 classes:

| Class Code | Full Medical Diagnostic Name | Clinical Nature | Risk Stratification |
| :--- | :--- | :--- | :--- |
| **`mel`** | Melanoma | Malignant neoplasm of melanocytes | **High Risk (Urgent Referral)** |
| **`bcc`** | Basal Cell Carcinoma | Malignant epidermal non-melanoma | **High Risk (Specialist Referral)** |
| **`akiec`** | Actinic Keratoses & Intraepithelial Carcinoma | Pre-cancerous / In-situ Carcinoma | **Medium Risk (Clinical Monitoring)** |
| **`bkl`** | Benign Keratosis-like Lesions | Benign (Seborrheic keratosis, solar lentigo) | **Low Risk (Benign / Routine)** |
| **`nv`** | Melanocytic Nevi | Common benign moles | **Low Risk (Benign / Routine)** |
| **`df`** | Dermatofibroma | Benign fibrous skin lesion | **Low Risk (Benign / Routine)** |
| **`vasc`** | Vascular Lesions | Benign angiomas, pyogenic granulomas | **Low Risk (Benign / Routine)** |

---

## 3. Deep Learning Model Architecture (MobileNetV2)

### 3.1 Why MobileNetV2?
- **Parameter Efficiency:** MobileNetV2 uses `2,554,119` (`2.55M`) parameters (`9.98 MB` checkpoint)—vastly more lightweight than ResNet-50 (~25M) or VGG-16 (~138M).
- **Point-of-Care Suitability:** Fast CPU inference latency (< 100 ms on a standard Intel Core i5), enabling real-time deployment on standard clinician laptops without high-end GPU hardware.
- **Inverted Residual Blocks & Linear Bottlenecks:** Memory-efficient feature reuse with skip connections between thin bottleneck layers, preserving manifold structure in dermatoscopic feature spaces.

```
Input Image (3 x 224 x 224)
        │
┌───────▼───────────────────────────┐
│ Conv2d + BatchNorm + ReLU6 (32ch) │
└───────┬───────────────────────────┘
        │
┌───────▼───────────────────────────┐
│ 17 Inverted Residual Blocks       │
│ • Bottleneck expansion (t=1 to 6) │
│ • Depthwise Separable Conv (3x3)  │
│ • Linear Bottleneck 1x1 Conv      │
│ • Residual Add (where stride=1)   │
└───────┬───────────────────────────┘
        │
┌───────▼───────────────────────────┐
│ Conv2d 1x1 + BatchNorm (1280ch)   │
└───────┬───────────────────────────┘
        │
┌───────▼───────────────────────────┐
│ AdaptiveAvgPool2d(1, 1)           │
└───────┬───────────────────────────┘
        │
┌───────▼───────────────────────────┐
│ Custom Classifier Head:           │
│ • Dropout(p=0.3)                  │
│ • Linear(1280 -> 256)             │
│ • ReLU()                          │
│ • Dropout(p=0.2)                  │
│ • Linear(256 -> 7)                │
└───────┬───────────────────────────┘
        │
Output Logits (Batch x 7)
        │
Softmax -> Class Probabilities (P(c) for c in 1..7)
```

### 3.2 Imbalance Management: Weighted Cross-Entropy Loss
In HAM10000, `nv` (Melanocytic Nevi) accounts for ~67% of all cases, while malignant melanoma (`mel`) accounts for ~11%, and rare benign classes like `df` or `vasc` represent under 2%. To prevent the model from degenerate convergence (predicting `nv` for every lesion), we employ class-weighted loss:
$$w_c = \frac{N}{C \times N_c}$$
where $N$ is total training samples, $C = 7$ is the number of classes, and $N_c$ is the frequency of class $c$.
The loss function is:
$$\mathcal{L} = -\sum_{c=1}^C w_c \cdot y_c \cdot \log(\hat{y}_c)$$

---

## 4. Inference & Clinical Risk Stratification Engine

### 4.1 Consistent Preprocessing Pipeline
Both training and inference adhere to identical normalization parameters:
$$\text{Resize}(224, 224) \longrightarrow \text{ToTensor}() \longrightarrow \text{Normalize}\left(\mu = \begin{bmatrix}0.485\\0.456\\0.406\end{bmatrix}, \sigma = \begin{bmatrix}0.229\\0.224\\0.225\end{bmatrix}\right)$$

### 4.2 Triage & Risk Interpretation Logic
The system does not simply output a raw label; it computes a multi-faceted clinical triage recommendation:
1. **Predicted Class:** $c^* = \arg\max_{c} P(c)$ with confidence score $P(c^*)$.
2. **Aggregated Malignancy Risk Score:**
   $$R_{\text{malignant}} = P(\text{mel}) + P(\text{bcc}) + P(\text{akiec})$$
3. **Risk Tier Assignment:**
   - **High Risk:** If $c^* \in \{\text{mel}, \text{bcc}\}$ OR $P(\text{mel}) > 0.30$ (prioritizing melanoma recall to minimize fatal false negatives).
   - **Medium Risk:** If $c^* == \text{akiec}$ OR $R_{\text{malignant}} > 0.40$.
   - **Low Risk:** If $c^* \in \{\text{nv}, \text{bkl}, \text{df}, \text{vasc}\}$ AND $R_{\text{malignant}} \le 0.40$.
4. **Clinical Action Directive:**
   - *High Risk:* Immediate referral for dermoscopic biopsy and dermatopathology review.
   - *Medium Risk:* In-person dermatological evaluation, photographic serial monitoring, or cryotherapy evaluation.
   - *Low Risk:* Routine self-monitoring under the ABCDE melanoma protocol (Asymmetry, Border, Color, Diameter, Evolving).

---

## 5. Streamlit User Interface Component Architecture

The user interface is designed with a modern clinical aesthetic and organized into four core functional views:

1. **Diagnosis & Risk Assessment View:**
   - Dual-input modes: Direct file uploader (PNG/JPG) or instant representative sample loader.
   - Real-time image preview with resolution and channel metadata.
   - Prominent Risk Alert Card with color-coded badges (Red = High Risk, Orange = Moderate Risk, Green = Low Risk).
   - Interactive Plotly horizontal bar chart displaying all seven probabilities with probability values.
   - Actionable referral recommendation.
2. **Model Performance & Evidence View:**
   - Displays evaluation results on the untouched test set.
   - Interactive Confusion Matrix heatmap.
   - Per-class precision, recall, and F1-score metric cards.
   - Training/Validation loss and accuracy convergence curves.
3. **Clinical & Dataset Information View:**
   - Diagnostic dictionary describing the pathophysiology and presentation of all 7 lesion types.
   - HAM10000 demographic breakdown (age, gender, anatomical sites).
   - Dermoscopy primer (explaining polarized vs non-polarized light imaging).
4. **Governance & Medical Disclaimer View:**
   - Explicit ethical and regulatory disclaimer indicating non-diagnostic AI status.
   - Course, academic institution, and author team credentials.

---

## 6. Input Validation & Fault Tolerance Architecture

```mermaid
flowchart TD
    In["User Uploads File"] --> V1{"File extension<br/>in (.png, .jpg, .jpeg)?"}
    V1 -- No --> E1["Display Warning: Invalid file format"]
    V1 -- Yes --> V2{"PIL can decode image?"}
    V2 -- No --> E2["Display Warning: Corrupted image stream"]
    V2 -- Yes --> V3{"Image has 3 channels (RGB)?"}
    V3 -- Grayscale/RGBA --> Conv["Convert to 3-Channel RGB"]
    V3 -- Yes --> V4{"Variance check<br/>(Is image completely blank/solid)?"}
    Conv --> V4
    V4 -- Variance < Threshold --> E3["Display Warning: Blank or low-information image"]
    V4 -- Normal --> Exec["Run Preprocessing & PyTorch Inference"]
```
