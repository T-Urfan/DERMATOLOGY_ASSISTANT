# HAM10000 DATASET ANALYSIS & PREPARATION REPORT
## Dermatology Assistant: Skin Lesion Classification and Risk Assessment System
**Course:** AI2002 – Artificial Intelligence, Fall 2026  
**Institution:** National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad Campus  
**Project Category:** Path A – Software-Based AI Project  
**Team Members:**  
- **Abdullah Mohzar** – 24i3124  
- **Sarim Saeed** – 24i3069  
- **Taaha Urfan** – 24i3083  
**Date:** November 26, 2026  
**Dataset Reference:** [HAM10000 / ISIC 2018 (Harvard Dataverse & Kaggle)](https://www.kaggle.com/datasets/nightfury007/ham10000-isic2018-raw)

---

## 1. Dataset Provenance & Overview

The **HAM10000** ("Human Against Machine with 10,000 training images") benchmark is a multi-source collection of dermatoscopic images assembled from ViDIR (Department of Dermatology, Medical University of Vienna) and Cliff Rosendahl's dermatologic clinic in Queensland, Australia (published by Tschandl, Rosendahl, and Kittler, *Scientific Data*, Nature Publishing Group, 2018).

The benchmark serves as the official training ground for the International Skin Imaging Collaboration (**ISIC 2018 Challenge, Task 3**). It comprises dermatoscopic images capturing pigmented and non-pigmented skin lesions across seven diagnostic categories.

### Key Macro Statistics
- **Total Validated Records:** **10,015 images**
- **Unique Lesions:** **7,470 distinct physical lesions**
- **Diagnostic Classes:** **7 classes**
- **Duplicate Records:** **0 duplicate entries**
- **Image Ground-Truth Modality (`dx_type`):**
  - Histopathology (`histo`): **5,340 images (53.32%)** — definitive gold-standard biopsy confirmation.
  - Follow-up examination (`follow_up`): **3,704 images (36.98%)** — confirmed stability over serial digital dermoscopy.
  - Expert consensus (`consensus`): **902 images (9.01%)**.
  - In-vivo Confocal Microscopy (`confocal`): **69 images (0.69%)**.

---

## 2. Seven-Class Diagnostic Taxonomy & Clinical Risk Stratification

The system maps each dermatoscopic category to a standardized clinical risk tier and recommended triage directive:

| Code | Diagnostic Name | Biological Nature | Dataset Count | Dataset % | Risk Tier | Clinical Action Directive |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`nv`** | Melanocytic Nevi | Benign melanocytic proliferation (common mole) | 6,705 | 66.95% | **Low Risk** | Routine observation; patient skin self-exam via ABCDE criteria. |
| **`mel`** | Melanoma | Malignant neoplasm of melanocytes | 1,113 | 11.11% | **High Risk** | **Immediate urgent dermatologist referral** for excisional biopsy. |
| **`bkl`** | Benign Keratosis-like Lesions | Benign (seborrheic keratosis, solar lentigo) | 1,099 | 10.97% | **Low Risk** | Reassure patient; observe for symptomatic irritation. |
| **`bcc`** | Basal Cell Carcinoma | Malignant non-melanoma epidermal neoplasm | 514 | 5.13% | **High Risk** | Dermatologist / surgical referral for staging and surgical excision. |
| **`akiec`** | Actinic Keratoses / Intraepithelial Carcinoma | Pre-cancerous / In-situ squamous carcinoma | 327 | 3.27% | **Medium Risk** | Clinical review; cryotherapy or topical fluorouracil evaluation. |
| **`vasc`** | Vascular Lesions | Benign angiomas, pyogenic granulomas | 142 | 1.42% | **Low Risk** | Routine observation; review if recurrent bleeding occurs. |
| **`df`** | Dermatofibroma | Benign cutaneous fibrohistiocytic nodule | 115 | 1.15% | **Low Risk** | Benign confirmation; conservative non-surgical management. |

---

## 3. Exploratory Data Analysis & Empirical Findings

### 3.1 Class Imbalance Analysis
The dataset exhibits extreme class imbalance:
- **Dominant Majority:** Melanocytic Nevi (`nv`) constitutes **66.95%** of all samples.
- **Critical Malignant Classes:** Melanoma (`mel`) and Basal Cell Carcinoma (`bcc`) combined make up **16.24%**.
- **Extreme Minority Classes:** Dermatofibroma (`df`) and Vascular Lesions (`vasc`) collectively represent only **2.57%**.

![Class Imbalance Distribution](figures/class_imbalance.png)

### 3.2 The Multi-Image Lesion Phenomenon & The Data Leakage Threat
A critical architectural finding from our empirical inspection is the multi-acquisition nature of the dataset:
- **Single-Image Lesions:** 5,514 lesions have exactly 1 image.
- **Multiple-Image Lesions:** **1,956 lesions (26.19% of all lesions)** possess multiple associated images (ranging from 2 up to 6 acquisitions).
  - 2 images per lesion: 1,544 lesions
  - 3 images per lesion: 350 lesions
  - 4 images per lesion: 45 lesions
  - 5 images per lesion: 11 lesions
  - 6 images per lesion: 6 lesions

![Images Per Lesion Distribution](figures/images_per_lesion.png)

> [!CAUTION]
> **Data Leakage Hazard:** If data splitting is performed naively at the image level without grouping by `lesion_id`, multiple images from the same patient lesion will be partitioned across both training and testing splits. The deep neural network will memorize background skin tone, illumination artifacts, or specific patient anatomical features, producing an artificially inflated test score that fails completely in real-world clinical deployment.

### 3.3 Demographic & Clinical Metadata Analysis
- **Patient Age:**
  - Mean: **51.9 years** | Median: **50.0 years** | Standard Deviation: **16.9 years**
  - Range: **0.0 to 85.0 years**
  - Missing values: **57 records (0.57%)**
- **Biological Sex:**
  - Male: **5,406 (53.98%)**
  - Female: **4,552 (45.45%)**
  - Unknown: **57 (0.57%)**
- **Top Anatomical Sites:**
  - Back: **2,192 (21.89%)**
  - Lower Extremity: **2,077 (20.74%)**
  - Trunk: **1,404 (14.02%)**
  - Upper Extremity: **1,118 (11.16%)**
  - Abdomen: **1,022 (10.20%)**
  - Face: **745 (7.44%)**
  - Chest: **407 (4.06%)**
  - Scalp: **128 (1.28%)**
  - Unknown / Unspecified: **186 (1.86%)**

![Demographic Distributions](figures/demographics.png)

---

## 4. Stratified Group Splitting Methodology (70 / 15 / 15)

To guarantee 100% statistical isolation while maintaining class representation, we developed and executed a **Stratified Group Partitioning Algorithm**:
1. Aggregate the dataset at the unique `lesion_id` level.
2. Group lesions by their confirmed diagnostic label (`dx`).
3. For each diagnostic category, deterministically shuffle the unique lesions using `RANDOM_SEED = 42`.
4. Allocate 70% of lesions to Train, 15% to Validation, and 15% to Test.
5. Map every image associated with a given `lesion_id` exclusively to that lesion's designated partition.

### Partitioning Results
```
Total Dataset: 10,015 Images (7,470 Unique Lesions)
│
├── Training Set (69.74%):    6,984 Images | 5,230 Unique Lesions
├── Validation Set (15.34%):  1,536 Images | 1,120 Unique Lesions
└── Test Set (14.93%):        1,495 Images | 1,120 Unique Lesions
```

### Formal Disjointness Verification
$$\text{Train}_{\text{lesions}} \cap \text{Val}_{\text{lesions}} = \emptyset \quad (\text{Overlap} = 0)$$
$$\text{Train}_{\text{lesions}} \cap \text{Test}_{\text{lesions}} = \emptyset \quad (\text{Overlap} = 0)$$
$$\text{Val}_{\text{lesions}} \cap \text{Test}_{\text{lesions}} = \emptyset \quad (\text{Overlap} = 0)$$
$$\text{Train}_{\text{images}} \cap \text{Val}_{\text{images}} = \emptyset \quad (\text{Overlap} = 0)$$
$$\text{Train}_{\text{images}} \cap \text{Test}_{\text{images}} = \emptyset \quad (\text{Overlap} = 0)$$
$$\text{Val}_{\text{images}} \cap \text{Test}_{\text{images}} = \emptyset \quad (\text{Overlap} = 0)$$

### Partition Class Distribution Alignment

| Class | Full Dataset % | Train Split % (6,984 imgs) | Val Split % (1,536 imgs) | Test Split % (1,495 imgs) |
| :--- | :---: | :---: | :---: | :---: |
| **`nv`** | 66.95% | **67.05%** | **66.54%** | **66.89%** |
| **`mel`** | 11.11% | **11.07%** | **11.20%** | **11.24%** |
| **`bkl`** | 10.97% | **11.05%** | **11.07%** | **10.50%** |
| **`bcc`** | 5.13% | **5.17%** | **4.95%** | **5.15%** |
| **`akiec`** | 3.27% | **3.22%** | **3.32%** | **3.41%** |
| **`vasc`** | 1.42% | **1.42%** | **1.50%** | **1.34%** |
| **`df`** | 1.15% | **1.02%** | **1.43%** | **1.47%** |

*Observation: The relative class proportions remain consistent across all three splits, ensuring unbiased training, reliable model selection, and realistic test evaluation.*

---

## 5. Class Imbalance Mitigation Strategy

To prevent the deep neural network from predicting the dominant `nv` class for every lesion, we implement **Class-Weighted Cross-Entropy Loss**.

### Mathematical Formulation
$$w_c = \frac{N_{\text{train}}}{C \times N_{c,\text{train}}}$$
where:
- $N_{\text{train}} = 6,984$ (total training samples)
- $C = 7$ (number of classes)
- $N_{c,\text{train}}$ = number of training samples in class $c$

### Computed Training Weights
- **`df` (Dermatofibroma):** **14.0523** (Most heavily weighted due to extreme sparsity: 71 samples)
- **`vasc` (Vascular Lesion):** **10.0779** (99 samples)
- **`akiec` (Actinic Keratosis):** **4.4343** (225 samples)
- **`bcc` (Basal Cell Carcinoma):** **2.7638** (361 samples)
- **`mel` (Melanoma):** **1.2907** (773 samples)
- **`bkl` (Benign Keratosis):** **1.2924** (772 samples)
- **`nv` (Melanocytic Nevus):** **0.2131** (Downweighted majority: 4,683 samples)

> [!NOTE]
> **Why Not Aggressive Oversampling?**  
> Artificially duplicating images of minority classes (like duplicating 71 `df` images 60 times) causes the network to memorize specific illumination artifacts, hair follicles, and dermatoscope lens rings present in those exact 71 photos. Combining mild data augmentation with exact mathematical loss weighting ensures clean gradient updates without synthetic overfitting.

---

## 6. Image Preprocessing & Data Augmentation Protocol

### 6.1 Standardization & Normalization
- **Resolution:** Resized to **$224 \times 224 \times 3$** (standard input dimension for MobileNetV2).
- **Color Format:** Forced conversion to 3-channel RGB.
- **Scaling:** Pixel intensity mapped from $[0, 255] \rightarrow [0.0, 1.0]$.
- **ImageNet Normalization:**
  $$\mu = [0.485, 0.456, 0.406], \quad \sigma = [0.229, 0.224, 0.225]$$

### 6.2 Data Augmentation Policy
Augmentation is strictly applied **ONLY to the training set**:
- `RandomHorizontalFlip(p=0.5)`: Skin lesions possess rotational invariance with respect to clinical orientation.
- `RandomVerticalFlip(p=0.5)`: Preserves diagnostic dermatoscopic features while breaking orientation bias.
- `RandomRotation(degrees=20)`: Slight angular perturbation reflecting varying handheld dermatoscope contact angles.
- `ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02)`: Accounts for inter-device variations in illumination and flash calibration.

### 6.3 Validation & Test Set Invariance
The validation and testing pipelines apply **zero random augmentation**:
$$\text{PIL Image} \longrightarrow \text{Resize}(224, 224) \longrightarrow \text{ToTensor}() \longrightarrow \text{Normalize}()$$
This guarantees repeatable and reliable evaluation.

---

## 7. Deliverables & Artifacts Generated

1. `src/data_loader.py`: Ingestion, file discovery, path mapping, and integrity verification.
2. `src/preprocessing.py`: Validation filters, transforms, and NumPy/PIL fallback pipelines.
3. `src/dataset.py`: PyTorch `HAM10000Dataset`, DataLoader factory, and class weight calculator.
4. `src/data_analysis.py`: Statistical EDA and matplotlib visualization generator.
5. `scripts/prepare_dataset.py`: Automated pipeline runner producing validated splits.
6. `data/processed/train_metadata.csv`: 6,984 training records (leak-free).
7. `data/processed/val_metadata.csv`: 1,536 validation records (leak-free).
8. `data/processed/test_metadata.csv`: 1,495 test records (leak-free).
9. `data/processed/split_summary.json`: Complete machine-readable audit trail.
10. `reports/figures/`: High-resolution figures (`class_imbalance.png`, `images_per_lesion.png`, `demographics.png`).

---

## 8. Identified Operational Issues & Immediate Next Steps

1. **Physical Image Files:**
   The metadata CSV has been downloaded, validated, and partitioned into clean train/val/test splits. The raw JPEG images (approx. 2.6 GB total across `HAM10000_images_part_1` and `HAM10000_images_part_2`) need to be placed into `data/raw/images/` or `data/raw/` by the user from Kaggle (`nightfury007/ham10000-isic2018-raw`).
2. **PyTorch Installation:**
   `pandas`, `numpy`, `pillow`, `matplotlib` are installed. Installing `torch` and `torchvision` (via `pip install --default-timeout=1000 torch torchvision`) will activate GPU/CPU tensor execution in the DataLoader.
3. **Representative Demo Samples:**
   Curating a small set of sample test images (1-2 per class) into `data/samples/` will enable instantaneous testing and UI demonstration even before full multi-gigabyte training runs.
