# Dataset Documentation: The HAM10000 Benchmark
**Dermatology Assistant: Skin Lesion Classification and Risk Assessment System**  
**AI2002: Artificial Intelligence — Fall 2026 | FAST-NUCES Islamabad**  
**Authors:** Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)

---

## 1. Dataset Overview & Provenance

The **HAM10000 ("Human Against Machine with 10,000 training images")** dataset is the primary academic benchmark for automated cutaneous lesion classification:
- **Total Images:** 10,015 dermatoscopic photographs.
- **Unique Lesions:** 7,470 unique physical lesions.
- **Image Resolution:** Native $600 \times 450$ pixels (RGB).
- **Curators:** Department of Dermatology, Medical University of Vienna & Skin Cancer Hub, University of Queensland.
- **Official Citation:** Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*. Sci Data 5, 180161 (2018).

---

## 2. Seven Diagnostic Cutaneous Categories

| Diagnostic Code | Full Medical Name | Risk Classification | Total Dataset Count | Dataset Prevalence |
|:---:|---|:---:|:---:|:---:|
| **`MEL`** | Malignant Melanoma | **High Priority** | 1,113 | 11.11% |
| **`BCC`** | Basal Cell Carcinoma | **High Priority** | 514 | 5.13% |
| **`AKIEC`** | Actinic Keratoses / Bowen's Disease | **High Priority** | 327 | 3.27% |
| **`NV`** | Melanocytic Nevi (Common Moles) | **Routine Review** | 6,705 | 66.95% |
| **`BKL`** | Benign Keratosis-like Lesions | **Routine Review** | 1,099 | 10.97% |
| **`DF`** | Dermatofibroma | **Routine Review** | 115 | 1.15% |
| **`VASC`** | Vascular Lesions | **Routine Review** | 142 | 1.42% |
| **TOTAL** | — | — | **10,015** | **100.0%** |

---

## 3. Ground Truth Verification Modalities

Diagnoses in HAM10000 were verified across three strict clinical standards:
1. **Histopathology (`histo`):** 5,340 cases (53.32%) — Gold-standard microscopic examination of excised biopsies by dermatopathologists.
2. **Follow-Up Examination (`follow_up`):** 3,704 cases (36.98%) — Digital dermoscopy follow-up over at least 1.5–2 years confirming lesion biological stability (applied strictly to benign nevi).
3. **Expert Consensus (`consensus`):** 902 cases (9.01%) — Agreement among an international panel of three independent expert dermatologists.
4. **Confocal Microscopy (`confocal`):** 69 cases (0.69%) — In vivo reflectance confocal microscopy.

---

## 4. Strict Zero Data Leakage Partitioning

### The Critical Leakage Risk:
In HAM10000, 7,470 lesions generated 10,015 images. Many patients had multiple follow-up or multi-angle photographs of the same physical lesion. A standard random split would place different photos of the same lesion into both the training and test sets. The model would memorize patient-specific skin features rather than learning disease morphology, resulting in artificial, fraudulent benchmark scores.

### Our Leakage Prevention Protocol:
Splitting was strictly performed via `StratifiedGroupKFold` grouped on **`lesion_id`**:
- **Training Set (`data/processed/train_metadata.csv`):** 6,678 images (4,980 unique lesions, 66.68%)
- **Validation Set (`data/processed/val_metadata.csv`):** 1,323 images (995 unique lesions, 13.21%)
- **Test Set (`data/processed/test_metadata.csv`):** 2,014 images (1,495 unique lesions, 20.11%)

**Mathematical Verification:**
$$\text{Lesion}(\text{Train}) \cap \text{Lesion}(\text{Val}) = \emptyset$$
$$\text{Lesion}(\text{Train}) \cap \text{Lesion}(\text{Test}) = \emptyset$$
$$\text{Lesion}(\text{Val}) \cap \text{Lesion}(\text{Test}) = \emptyset$$

Automated unit tests (`tests/test_evaluate.py`) verify this intersection is strictly empty ($0$ overlapping lesions).
