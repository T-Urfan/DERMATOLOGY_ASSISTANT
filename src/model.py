"""
MobileNetV2 Deep Transfer Learning Architecture for Skin Lesion Classification.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar, Sarim Saeed, Taaha Urfan
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import NUM_CLASSES, CLASS_MAP, INDEX_TO_CLASS, CLASS_NAMES

try:
    import torch
    import torch.nn as nn
    import torchvision.models as models
    from torchvision.models import MobileNet_V2_Weights
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    # Fallback placeholder for structural validation
    nn = object


class SkinLesionMobileNetV2(nn.Module if TORCH_AVAILABLE else object):
    """
    MobileNetV2 Transfer Learning Architecture customized for 7-class dermatoscopy.
    
    Structure:
      1. Pretrained MobileNetV2 feature backbone (Inverted Residual Blocks).
      2. Adaptive Average Pooling (1280 channels).
      3. Custom Dropout + Linear(1280 -> 256) + ReLU + Dropout + Linear(256 -> 7) Head.
      4. Staged transfer learning: supports freezing backbone and unfreezing deeper layers.
    """
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        hidden_dim: int = 256,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch and torchvision are required to instantiate SkinLesionMobileNetV2.")
        super().__init__()

        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.hidden_dim = hidden_dim

        # 1. Load MobileNetV2 with ImageNet weights
        if pretrained:
            weights = MobileNet_V2_Weights.DEFAULT
            self.backbone = models.mobilenet_v2(weights=weights)
        else:
            self.backbone = models.mobilenet_v2(weights=None)

        # 2. Extract feature extractor
        in_features = self.backbone.classifier[1].in_features  # 1280

        # 3. Replace original classifier with specialized 7-class head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.7),
            nn.Linear(hidden_dim, num_classes)
        )

        self.is_frozen = False

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        Forward pass returning raw unnormalized logits of shape (batch_size, 7).
        """
        return self.backbone(x)

    def predict_proba(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        Forward pass returning softmax probability distributions over 7 classes.
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def freeze_backbone(self) -> None:
        """
        Freeze all layers in the feature extractor backbone.
        Only parameters in the classification head will receive gradient updates.
        """
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        self.is_frozen = True

    def unfreeze_backbone(self) -> None:
        """
        Unfreeze all parameters throughout the entire network.
        """
        for param in self.parameters():
            param.requires_grad = True
        self.is_frozen = False

    def unfreeze_deep_layers(self, num_blocks: int = 4) -> None:
        """
        Fine-tuning mechanism: Keep early convolutional feature extractors frozen,
        while unfreezing the deepest inverted residual blocks.
        
        Args:
            num_blocks: Number of trailing blocks in features (out of 19) to unfreeze.
        """
        # First ensure all feature layers are frozen
        self.freeze_backbone()

        # MobileNetV2 features has 19 child modules (0 to 18)
        feature_layers = list(self.backbone.features.children())
        total_layers = len(feature_layers)
        unfreeze_start = max(0, total_layers - num_blocks)

        for i in range(unfreeze_start, total_layers):
            for param in feature_layers[i].parameters():
                param.requires_grad = True

        self.is_frozen = False

    def get_parameter_summary(self) -> Dict[str, int]:
        """
        Return breakdown of total, trainable, and frozen parameters.
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "frozen_parameters": frozen_params,
        }


def build_model(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    dropout_rate: float = 0.3,
) -> "SkinLesionMobileNetV2":
    """
    Factory function to build and configure the skin lesion classification model.
    """
    model = SkinLesionMobileNetV2(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout_rate=dropout_rate,
    )
    if freeze_backbone:
        model.freeze_backbone()
    return model


if __name__ == "__main__":
    if TORCH_AVAILABLE:
        model = build_model(freeze_backbone=True)
        stats = model.get_parameter_summary()
        print("Model instantiated successfully!")
        print(f"Total Parameters:     {stats['total_parameters']:,}")
        print(f"Trainable Parameters: {stats['trainable_parameters']:,}")
        print(f"Frozen Parameters:    {stats['frozen_parameters']:,}")
        
        # Test forward pass with dummy tensor
        dummy = torch.randn(2, 3, 224, 224)
        out = model(dummy)
        print(f"Dummy output shape:   {out.shape} (Expected: [2, 7])")
    else:
        print("PyTorch not installed yet. Model definition ready for import.")
