# University Viva Voce & Evaluation Committee Defense Guide
**Dermatology Assistant: Skin Lesion Classification and Risk Assessment System**  
**AI2002: Artificial Intelligence — Fall 2026 | FAST-NUCES Islamabad**  
**Project Team:** Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)

---

## 🎯 Executive Defense Strategy

When defending this project before the university evaluation committee:
1. **Highlight Engineering Rigor:** Emphasize our strict zero data leakage splitting grouped by `lesion_id`, modular code structure, and automated 23-test QA suite.
2. **Present Real Benchmark Results & Safety Honesty:** Confidently walk through our genuine **81.88% test accuracy** and **0.9469 Macro ROC-AUC** (all 7 classes $> 0.90$ AUC), while candidly explaining the remaining **100 Melanoma false negatives** ($54.95\%$ argmax recall / $61.71\%$ at `P(mel) >= 0.30`) so the committee sees authentic clinical-safety awareness.
3. **Showcase Real-World Deployment:** Emphasize the live Streamlit application operating with **62.31 ms mean CPU inference latency** and the transparent clinical referral protocol.

---

## 💬 Top 10 Anticipated Viva Questions & Model Answers

### Q1: Why did you choose MobileNetV2 instead of heavier architectures like ResNet-50 or VGG-16?
**Model Answer:**  
*"MobileNetV2 was selected because primary care clinics and telemedicine triage points frequently operate on standard CPU workstations without dedicated NVIDIA GPUs. Standard VGG-16 has over 138 million parameters and ResNet-50 has 25 million. MobileNetV2 uses depthwise separable convolutions and inverted residuals to achieve high representational power with only 2,554,119 parameters and a 9.98 MB checkpoint. Our benchmarks show an average CPU inference latency of 62.31 ms (16.05 predictions/second), enabling instantaneous, low-cost screening."*

---

### Q2: What is the patient data leakage problem in HAM10000, and how did your team prevent it?
**Model Answer:**  
*"In the HAM10000 dataset, there are 10,015 images corresponding to 7,470 unique physical lesions. Patients often have multiple photographs taken of the same lesion at different angles or follow-up visits. A naive random train/test split would place images of the same patient's lesion into both training and test sets. The model would memorize patient skin tone and background artifacts, yielding fraudulently high test accuracy. We prevented this by grouping splits strictly by `lesion_id`. Automated unit tests confirm that the intersection of lesion IDs between train, val, and test sets is exactly zero."*

---

### Q3: Explain your Two-Stage Transfer Learning protocol. Why not train the whole network from the start?
**Model Answer:**  
*"If we update all layers simultaneously from the start, large random gradients from the newly initialized linear classification head would propagate back and cause catastrophic forgetting—destroying the valuable pretrained low-level edge and texture detectors in the ImageNet backbone.  
In **Stage 1** (Epochs 1–5), we freeze the entire backbone and train only our custom `Dropout(0.3) -> Linear(1280, 256) -> BatchNorm1d(256) -> ReLU -> Dropout(0.21) -> Linear(256, 7)` head under AdamW (LR = $3 \times 10^{-4}$). Once the head is stable, in **Stage 2** (Epochs 6–25) we unfreeze the backbone and fine-tune end-to-end under differential learning rates (backbone features LR = $5 \times 10^{-5}$, head LR = $2 \times 10^{-4}$) with cosine annealing, smoothed class weights, and label smoothing (0.05) so convolutional filters adapt to dermoscopic pigment networks."*

---

### Q4: Your model achieves 81.88% accuracy and 0.9469 Macro ROC-AUC, yet misses 100 out of 222 test melanomas under standard argmax. Why?
**Model Answer:**  
*"First, because we enforced strict lesion-level grouping (`lesion_id`), 81.88% test accuracy and 0.9469 Macro ROC-AUC match peer-reviewed single-model MobileNetV2 baselines on HAM10000 (whereas papers reporting 90%+ often leak duplicate patient images across train and test splits).  
Second, Melanoma (`MEL`, 11.1%) shares visual characteristics with benign Melanocytic Nevi (`NV`, 67%) and Benign Keratosis (`BKL`, 11%). Even though Melanoma's ROC-AUC is **0.9029**—showing strong probability ranking—thresholding at standard argmax yields 54.95% sensitivity. That is why we added a **Melanoma Safety Override (`P(mel) >= 0.30`)** raising recall to **61.71%**, and why we explicitly refuse to call the system clinically safe without a dermatologist."*

---

### Q5: How could Melanoma sensitivity and DF recall be pushed even higher in future work?
**Model Answer:**  
*"We have established a clear 3-step technical roadmap:  
1. **Focal Loss ($\gamma = 2.0$):** Down-weights easy benign Nevi predictions and concentrates gradients on hard borderline `MEL` vs `NV`/`BKL` and rare `DF` cases (currently 27.27% recall due to only 22 test samples).  
2. **Asymmetric Decision Threshold Calibration:** Tune the screening threshold directly on validation ROC curves to guarantee $\ge 90\text{--}95\%$ Melanoma recall at the cost of acceptable false-positive referrals.  
3. **Higher Resolution / Multi-Model Ensembling:** Train at $384\times384$ or ensemble MobileNetV2 with EfficientNet-B0 / ViT-B/16 plus DullRazor hair removal."*

---

### Q6: How does depthwise separable convolution work mathematically?
**Model Answer:**  
*"Standard convolution applies a $D_K \times D_K \times M$ filter across all $M$ input channels simultaneously to produce $N$ output channels, requiring $D_K \cdot D_K \cdot M \cdot N \cdot D_F \cdot D_F$ operations.  
Depthwise separable convolution splits this into two steps:  
1. **Depthwise convolution:** Applies a single $D_K \times D_K \times 1$ filter per input channel ($D_K^2 \cdot M \cdot D_F^2$ operations).  
2. **Pointwise convolution:** Applies a $1 \times 1 \times M$ filter across channels to create $N$ outputs ($M \cdot N \cdot D_F^2$ operations).  
The computational reduction ratio is:  
$$\frac{D_K^2 \cdot M \cdot D_F^2 + M \cdot N \cdot D_F^2}{D_K^2 \cdot M \cdot N \cdot D_F^2} = \frac{1}{N} + \frac{1}{D_K^2}$$  
For $3 \times 3$ kernels ($D_K = 3$), this reduces computations by approximately $8\times$ to $9\times$."*

---

### Q7: Explain the clinical referral mapping. Why are MEL, BCC, and AKIEC High-Priority?
**Model Answer:**  
*"In clinical oncology, false negatives for malignant lesions are potentially fatal.  
- **MEL (Melanoma):** Highly aggressive, prone to rapid lymph node and distant metastasis; early excision is lifesaving.  
- **BCC (Basal Cell Carcinoma):** Malignant skin cancer capable of extensive local tissue invasion and disfigurement.  
- **AKIEC (Actinic Keratosis):** Pre-malignant squamous cell carcinoma in situ with potential to turn invasive.  
Therefore, these three categories—as well as any lesion with `P(MEL) >= 0.30` or combined `P(MEL+BCC+AKIEC) >= 0.40`—automatically trigger a **High-Priority Referral** recommending prompt face-to-face dermatologist assessment and biopsy. BKL, DF, NV, and VASC below safety thresholds trigger a **Routine Clinical Review** recommendation. If model confidence is $< 35\%$ or margin $< 5\%$ (without triggering the MEL override), the prediction is explicitly flagged as **Inconclusive** and never described as reassuring."*

---

### Q8: How did you ensure the Streamlit application does not reload the model on every user interaction?
**Model Answer:**  
*"Streamlit re-executes Python scripts from top to bottom on every user widget interaction (e.g., button clicks, file uploads). Re-loading PyTorch weights on every rerun would cause multi-second UI lag and memory leaks. In `src/prediction_service.py`, we wrapped model loading inside `@st.cache_resource(show_spinner=False)`. Streamlit loads the MobileNetV2 checkpoint into process memory once and caches the reference, reducing subsequent inference calls to pure tensor execution (< 30 ms)."*

---

### Q9: How does the application handle corrupted, tiny, or transparent images?
**Model Answer:**  
*"Our QA pipeline in `src/preprocessing.py` and `src/prediction_service.py` executes strict quality checks:  
1. **File Extension & Size:** Accepts only JPG, JPEG, and PNG under 15 MB.  
2. **Corrupted File Detection:** Calls `PIL.Image.open().load()` to force byte decoding; corrupt streams are caught and rejected with descriptive warnings.  
3. **Dimension Gate:** Rejects images smaller than $64 \times 64$ pixels because downsampled micro-thumbnails lack diagnostic validity.  
4. **RGBA Transparency:** If an RGBA PNG is uploaded, it is composited onto a pure white background using its alpha channel mask before conversion to RGB, avoiding black edge artifacts.  
5. **Variance Check:** Calculates color variance to reject completely blank, solid white, or solid black images."*

---

### Q10: What are your key contributions and team division of labor?
**Model Answer:**  
*"Our team followed an agile, modular division of responsibilities:  
- **Abdullah Mohzar (24i3124):** Designed the MobileNetV2 architecture with custom dropout head, built the PyTorch training loop (`src/train.py`), and orchestrated learning rate schedules.  
- **Sarim Saeed (24i3069):** Led data engineering, implemented zero-leakage `lesion_id` grouping (`scripts/prepare_dataset.py`), and conducted exploratory data analysis on class imbalance and patient demographics.  
- **Taaha Urfan (24i3083):** Engineered the multi-class evaluation engine (`src/evaluate.py`), formulated the clinical triage logic, developed the multi-page Streamlit healthcare application, and constructed the automated 23-case QA testing framework."*
