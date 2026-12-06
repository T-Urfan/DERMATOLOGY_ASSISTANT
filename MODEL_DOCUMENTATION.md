# Model Architecture and Training Documentation
**Dermatology Assistant: Skin Lesion Classification and Risk Assessment System**  
**AI2002: Artificial Intelligence — Fall 2026 | FAST-NUCES Islamabad**  
**Authors:** Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)

---

## 1. Model Architecture: MobileNetV2

The **Dermatology Assistant** uses **MobileNetV2** (Sandler et al., 2018), a deep convolutional neural network optimized for low memory footprint, high parameter efficiency, and fast CPU inference.

### Key Architectural Mechanisms:
1. **Depthwise Separable Convolutions:** Standard $3 \times 3$ convolutions are factorized into:
   - A $3 \times 3$ depthwise convolution applying one filter per input channel.
   - A $1 \times 1$ pointwise convolution linearly combining outputs.
   - Computational savings: Approximately $8\times$ to $9\times$ fewer multiply-accumulate (MAC) operations compared to standard convolution.
2. **Inverted Residual Blocks:** Unlike classical ResNet architectures where residual skip connections link high-dimensional representations, MobileNetV2 connects low-dimensional bottleneck layers.
3. **Linear Bottlenecks:** Non-linear activation functions (ReLU6) are omitted in the narrow bottleneck layers, preventing non-linearities from destroying representational manifolds.

### Model Parameter Specifications:
- **Base Backbone:** MobileNetV2 (`ImageNet1K_V2` Pretrained)
- **Input Shape:** $(3, 224, 224)$ RGB (bilinear resize + ImageNet normalization)
- **Bottleneck Output Dimension:** 1,280 features
- **Custom Classification Head:**
  ```python
  nn.Sequential(
      nn.Dropout(p=0.30),
      nn.Linear(in_features=1280, out_features=256),
      nn.BatchNorm1d(256),
      nn.ReLU(inplace=True),
      nn.Dropout(p=0.21),
      nn.Linear(in_features=256, out_features=7),
  )
  ```
- **Total Parameters:** **2,554,119** (~2.55 Million parameters)
- **Inference Checkpoint Size on Disk:** **9.98 MB** (`models/best_model.pth`)

---

## 2. Two-Stage Transfer Learning Protocol (25 Epochs on T4 GPU)

To transfer knowledge from the broad ImageNet visual domain to dermoscopic lesion patterns without destabilizing low-level edge/texture weights:

```mermaid
flowchart TD
    A["ImageNet1K_V2 Pretrained MobileNetV2"] --> B["Stage 1: Head Warmup (Epochs 1-5)"]
    B -->|"Backbone Frozen | Train 256-Unit Head | AdamW LR=3e-4"| C["Stabilized 256-Dim MLP Head"]
    C --> D["Stage 2: End-to-End Fine-Tuning (Epochs 6-25)"]
    D -->|"Full Backbone Unfrozen | Features LR=5e-5, Head LR=2e-4 | Cosine Annealing"| E["Final Checkpoint (models/best_model.pth, 9.98 MB)"]
```

### Stage 1: Classifier Head Warmup (Epochs 1–5)
- **Backbone Status:** 100% Frozen (`requires_grad = False`).
- **Trainable Layers:** Custom 256-unit classification head only (`330,247` parameters).
- **Optimizer & Learning Rate:** AdamW, $\text{LR} = 3 \times 10^{-4}$, Weight Decay = $1 \times 10^{-4}$, Cosine Annealing.
- **Objective:** Stabilize the newly initialized head weights before unfreezing backbone convolutional layers.

### Stage 2: End-to-End Fine-Tuning (Epochs 6–25)
- **Backbone Status:** Entire network unfrozen (`requires_grad = True`).
- **Differential Learning Rates:** Backbone features $\text{LR} = 5 \times 10^{-5}$; Classification head $\text{LR} = 2 \times 10^{-4}$ with Cosine Annealing.
- **Objective:** Adapt higher-order convolutional filters to subtle dermatoscopic criteria (pigment network reticulation, blue-white veils, and arborizing vessels).

---

## 3. Loss Function & Imbalance Compensation

The HAM10000 dataset is heavily skewed (67% Nevi). Training employs **Smoothed Inverse-Frequency Weighted Cross-Entropy Loss** with Label Smoothing ($\epsilon = 0.05$):
$$w_c = \sqrt{\frac{N_{\text{total}}}{C \cdot N_c}}$$
$$\mathcal{L} = -\sum_{c=1}^C w_c \cdot y_c^{\text{smooth}} \log(\hat{y}_c)$$

---

## 4. Evaluation Metrics on Untouched Test Partition

Evaluation was conducted strictly on the **sealed test partition** ($N = 2{,}014$ cases, `1,495` unique lesions) with **zero data leakage**:
- **Overall Accuracy:** `81.88%`
- **Balanced Accuracy:** `65.56%`
- **Macro Precision:** `65.26%`
- **Macro Recall (Sensitivity):** `65.56%`
- **Macro F1-Score:** `64.55%`
- **Weighted F1-Score:** `81.72%`
- **Macro ROC-AUC (OvR):** `0.9469` (all 7 classes $> 0.90$ AUC)
- **Melanoma Sensitivity:** `54.95%` argmax (`122 TP / 100 FN`), `61.71%` at `P(mel) >= 0.30` triage threshold (`137/222` flagged)

### Diagnostic Observations & Limitations:
Two-stage GPU transfer learning (5-epoch frozen head warmup + 20-epoch full backbone fine-tuning with differential learning rates) achieved strong generalization across all seven lesion categories. Primary remaining errors occur on visually overlapping pigmented lesions (`MEL` vs. `NV` and `BKL`) and the ultra-rare `DF` class (22 test samples, 27.27% recall despite 0.9422 AUC). Consistent with medical AI safety rules, the model is documented strictly as an academic screening aid—not clinically validated.
