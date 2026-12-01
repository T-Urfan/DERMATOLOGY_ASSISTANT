"""
Script to generate notebooks/02_model_training.ipynb with comprehensive
step-by-step transfer learning walkthrough, formulas, code cells, and explanations.
"""

import json
from pathlib import Path

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# AI2002: Artificial Intelligence – Fall 2026\n",
            "## Dermatology Assistant: Skin Lesion Classification and Risk Assessment System\n",
            "### Notebook 02: MobileNetV2 Deep Transfer Learning & Training Pipeline\n",
            "**Group Members:**\n",
            "- Abdullah Mohzar (24i3124) – Lead ML & Training Engineer\n",
            "- Sarim Saeed (24i3069) – Deep Learning Specialist & Model Architect\n",
            "- Taaha Urfan (24i3083) – Software Engineer & UI Lead\n\n",
            "**Project Category:** Path A – Software-Based AI Project  \n",
            "**Model:** Pretrained MobileNetV2 with Two-Stage Transfer Learning  \n",
            "**Target:** 7-Class HAM10000 Skin Lesion Diagnosis (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 1. Environment Verification & Library Setup\n",
            "Verify PyTorch, torchvision, device availability (CPU/CUDA), and load project modules."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import sys\n",
            "import json\n",
            "from pathlib import Path\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "\n",
            "# Ensure project root is in sys.path\n",
            "ROOT_DIR = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n",
            "if str(ROOT_DIR) not in sys.path:\n",
            "    sys.path.insert(0, str(ROOT_DIR))\n",
            "\n",
            "import torch\n",
            "import torch.nn as nn\n",
            "import torchvision\n",
            "\n",
            "from src.config import (\n",
            "    CLASS_MAP, INDEX_TO_CLASS, CLASS_NAMES, RISK_MAPPING,\n",
            "    TRAIN_METADATA_CSV, VAL_METADATA_CSV, TEST_METADATA_CSV,\n",
            "    BATCH_SIZE, LEARNING_RATE, IMAGE_SIZE\n",
            ")\n",
            "from src.model import build_model\n",
            "from src.dataset import compute_class_weights\n",
            "from src.train import DermatologyTrainer\n",
            "from src.inference import SkinLesionPredictor\n",
            "\n",
            "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
            "print(f'PyTorch Version:    {torch.__version__}')\n",
            "print(f'Torchvision:        {torchvision.__version__}')\n",
            "print(f'Compute Device:     {device}')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 2. MobileNetV2 Architecture & Transfer Learning Strategy\n",
            "We utilize **MobileNetV2** pretrained on ImageNet-1K.\n",
            "- MobileNetV2 is composed of **Inverted Residual Blocks** with linear bottlenecks and depthwise separable convolutions.\n",
            "- Parameter count: ~3.5 Million parameters (extremely lightweight and efficient for point-of-care clinical inference on CPU).\n",
            "- Custom classification head replaces the original 1000-class ImageNet classifier:\n",
            "  `Dropout(0.3) -> Linear(1280, 256) -> BatchNorm1d(256) -> ReLU -> Dropout(0.21) -> Linear(256, 7)`"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "model = build_model(pretrained=True, freeze_backbone=True)\n",
            "stats = model.get_parameter_summary()\n",
            "print('--- MobileNetV2 Parameter Breakdown (Stage 1: Frozen Backbone) ---')\n",
            "print(f\"Total Parameters:     {stats['total_parameters']:,}\")\n",
            "print(f\"Trainable Parameters: {stats['trainable_parameters']:,} (Classifier Head Only)\")\n",
            "print(f\"Frozen Parameters:    {stats['frozen_parameters']:,}\")\n",
            "\n",
            "# Verify output dimension with dummy tensor\n",
            "dummy_x = torch.randn(2, 3, 224, 224)\n",
            "with torch.no_grad():\n",
            "    dummy_out = model(dummy_x)\n",
            "print(f'Forward pass verification: Output shape = {dummy_out.shape} for input (2, 3, 224, 224)')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 3. Load Processed Partition Metadata (Zero Leakage Check)\n",
            "Load `train_metadata.csv` (6,984 samples) and `val_metadata.csv` (1,536 samples)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "train_df = pd.read_csv(ROOT_DIR / 'data' / 'processed' / 'train_metadata.csv')\n",
            "val_df   = pd.read_csv(ROOT_DIR / 'data' / 'processed' / 'val_metadata.csv')\n",
            "test_df  = pd.read_csv(ROOT_DIR / 'data' / 'processed' / 'test_metadata.csv')\n",
            "\n",
            "print(f'Training Samples:   {len(train_df):,}')\n",
            "print(f'Validation Samples: {len(val_df):,}')\n",
            "print(f'Testing Samples:    {len(test_df):,} (Sealed / Untouched)')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 4. Class Imbalance Mitigation: Inverse Frequency Loss Weights\n",
            "Formulation:\n",
            "$$w_c = \\frac{N}{C \\times N_c}$$\n",
            "This penalizes misclassifications on rare and lethal classes like Melanoma (`mel`) and Dermatofibroma (`df`), "
            "preventing the model from trivial collapse onto the dominant Nevus (`nv`) majority."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "weights_info = compute_class_weights(train_df, method='balanced')\n",
            "print('Computed Balanced Training Loss Weights:')\n",
            "for dx, w in weights_info['weights_by_dx'].items():\n",
            "    print(f'  {dx:<6} ({CLASS_NAMES[dx]:<45}): weight = {w}')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 5. Two-Stage Transfer Learning Protocol\n",
            "1. **Stage 1 (Head Tuning):** Convolutional backbone is frozen. Only the custom 7-class head is trained with learning rate $\\eta = 10^{-3}$.\n",
            "2. **Stage 2 (Deep Fine-Tuning):** Deepest inverted residual blocks (blocks 15 to 18) are unfrozen and fine-tuned with a lower learning rate $\\eta = 10^{-5}$ using Cosine Annealing."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Demonstrate unfreezing deep layers\n",
            "model.unfreeze_deep_layers(num_blocks=4)\n",
            "stats_stage2 = model.get_parameter_summary()\n",
            "print('--- MobileNetV2 Parameter Breakdown (Stage 2: Deep Fine-Tuning) ---')\n",
            "print(f\"Total Parameters:     {stats_stage2['total_parameters']:,}\")\n",
            "print(f\"Trainable Parameters: {stats_stage2['trainable_parameters']:,} (Head + Deep Inverted Residual Blocks)\")\n",
            "print(f\"Frozen Parameters:    {stats_stage2['frozen_parameters']:,} (Low-level edge/texture filters preserved)\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 6. Training Pipeline Execution & History Visualization\n",
            "Run training using `DermatologyTrainer` with early stopping tracking Validation Macro F1."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "trainer = DermatologyTrainer(\n",
            "    batch_size=16,\n",
            "    learning_rate=1e-4,\n",
            "    num_epochs=4,\n",
            "    patience=3,\n",
            "    seed=42,\n",
            "    device='cpu'\n",
            ")\n",
            "\n",
            "# Execute training run (2 Stage-1 epochs + 2 Stage-2 epochs)\n",
            "results = trainer.train(\n",
            "    train_df=train_df.head(200),  # Representative sample for immediate notebook verification\n",
            "    val_df=val_df.head(50),\n",
            "    stage1_epochs=2,\n",
            "    stage2_epochs=2,\n",
            "    resume_checkpoint=False\n",
            ")\n",
            "\n",
            "print(f'Training Completed in:   {results[\"total_duration_sec\"]} seconds')\n",
            "print(f'Best Validation Macro F1:{results[\"best_val_macro_f1\"]:.4f}')\n",
            "print(f'Best Checkpoint Path:    {results[\"best_checkpoint_path\"]}')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 7. Training Loss & Macro F1 Convergence Curves"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "history_csv = ROOT_DIR / 'reports' / 'training_history.csv'\n",
            "if history_csv.exists():\n",
            "    hist_df = pd.read_csv(history_csv)\n",
            "    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n",
            "    \n",
            "    # Loss curve\n",
            "    ax1.plot(hist_df['epoch'], hist_df['train_loss'], 'b-o', label='Train Loss')\n",
            "    ax1.plot(hist_df['epoch'], hist_df['val_loss'], 'r--s', label='Val Loss')\n",
            "    ax1.set_title('Cross-Entropy Loss vs. Epochs', fontweight='bold')\n",
            "    ax1.set_xlabel('Epoch')\n",
            "    ax1.set_ylabel('Loss')\n",
            "    ax1.grid(True, linestyle='--', alpha=0.6)\n",
            "    ax1.legend()\n",
            "    \n",
            "    # Macro F1 curve\n",
            "    ax2.plot(hist_df['epoch'], hist_df['train_macro_f1'], 'g-o', label='Train Macro F1')\n",
            "    ax2.plot(hist_df['epoch'], hist_df['val_macro_f1'], 'm--^', label='Val Macro F1')\n",
            "    ax2.set_title('Macro F1-Score vs. Epochs', fontweight='bold')\n",
            "    ax2.set_xlabel('Epoch')\n",
            "    ax2.set_ylabel('Macro F1-Score')\n",
            "    ax2.grid(True, linestyle='--', alpha=0.6)\n",
            "    ax2.legend()\n",
            "    \n",
            "    plt.tight_layout()\n",
            "    plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 8. End-to-End Inference & Clinical Triage Verification\n",
            "Test single-image inference with `SkinLesionPredictor`."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from PIL import Image\n",
            "# Generate synthetic dermatoscopic test pattern for pipeline demonstration\n",
            "test_pattern = np.full((224, 224, 3), 120, dtype=np.uint8)\n",
            "test_pattern[80:144, 80:144] = [180, 50, 40]  # Simulated lesion center\n",
            "pil_test_img = Image.fromarray(test_pattern)\n",
            "\n",
            "predictor = SkinLesionPredictor(checkpoint_path=results['best_checkpoint_path'], device='cpu')\n",
            "prediction = predictor.predict(pil_test_img)\n",
            "\n",
            "print('--- INFERENCE & CLINICAL TRIAGE RESULT ---')\n",
            "print(f\"Predicted Diagnosis:    {prediction['predicted_name']} ({prediction['predicted_class'].upper()})\")\n",
            "print(f\"Confidence:             {prediction['confidence_percentage']}%\")\n",
            "print(f\"Assigned Risk Tier:     {prediction['risk_assessment']['tier']} ({prediction['risk_assessment']['severity'].upper()})\")\n",
            "print(f\"Urgency:                {prediction['risk_assessment']['urgency']}\")\n",
            "print(f\"Clinical Action:        {prediction['risk_assessment']['action']}\")\n",
            "print('\\nAll 7 Category Probabilities:')\n",
            "for p_item in prediction['ordered_probabilities']:\n",
            "    print(f\"  {p_item['code'].upper():<6} ({p_item['name']:<42}): {p_item['percentage']:>6.2f}%\")"
        ]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.12.10"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

nb_path = Path("notebooks/02_model_training.ipynb")
with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Generated {nb_path} with {len(cells)} cells.")
