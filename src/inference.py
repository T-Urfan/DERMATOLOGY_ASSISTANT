"""
Inference and Clinical Triage Prediction Engine for Skin Lesion Classification.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar, Sarim Saeed, Taaha Urfan
"""

import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image

# Ensure project root is accessible
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_MAP,
    INDEX_TO_CLASS,
    CLASS_NAMES,
    CLASS_DESCRIPTIONS,
    RISK_MAPPING,
    MELANOMA_RECALL_THRESHOLD,
    MALIGNANCY_COMBINED_THRESHOLD,
    BEST_MODEL_CHECKPOINT,
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    MEDICAL_DISCLAIMER,
)
from src.preprocessing import validate_image_quality, preprocess_numpy

logger = logging.getLogger("inference")

# Check for PyTorch availability
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class SkinLesionPredictor:
    """
    Production-ready inference wrapper for the trained MobileNetV2 dermatology model.
    """
    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for SkinLesionPredictor.")

        if checkpoint_path is None:
            checkpoint_path = BEST_MODEL_CHECKPOINT

        self.checkpoint_path = Path(checkpoint_path)

        # Device determination: CUDA GPU or CPU
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = None
        self.metadata = {}
        self._load_model()

    def _load_model(self) -> None:
        """
        Load model weights from checkpoint into evaluation mode.
        """
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at: {self.checkpoint_path}. "
                "Please run training first or provide a valid checkpoint path."
            )

        logger.info(f"Loading checkpoint from: {self.checkpoint_path} onto {self.device}")
        from src.model import build_model

        # Instantiate base architecture
        self.model = build_model(pretrained=False, freeze_backbone=False)

        # Load weights
        try:
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["state_dict"])
            self.metadata = checkpoint.get("metadata", {})
        elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.metadata = checkpoint.get("metadata", {})
        else:
            self.model.load_state_dict(checkpoint)

        self.model.to(self.device)
        self.model.eval()
        logger.info("Model loaded successfully in evaluation mode.")

    def preprocess_image(self, image: Union[str, Path, Image.Image]) -> "torch.Tensor":
        """
        Apply identical validation and preprocessing transforms as training.
        Returns:
            torch.Tensor of shape (1, 3, 224, 224)
        """
        valid, err, pil_img = validate_image_quality(image)
        if not valid:
            raise ValueError(f"Image validation failed: {err}")

        chw_arr = preprocess_numpy(pil_img)
        tensor = torch.from_numpy(chw_arr).unsqueeze(0).to(self.device)  # Add batch dimension
        return tensor

    def predict(
        self,
        image: Union[str, Path, Image.Image],
    ) -> Dict:
        """
        Perform inference and risk stratification on a skin lesion image.
        
        Args:
            image: Path to image file or PIL Image instance.
            
        Returns:
            dict containing:
              - predicted_class: Short code (e.g. 'mel')
              - predicted_name: Full clinical name
              - confidence: Model softmax probability for top class (float)
              - raw_logits: Dict of raw logits per class
              - probabilities: Dict of softmax probabilities per class
              - risk_assessment: Clinical risk assessment and referral directive
              - medical_disclaimer: Mandatory disclaimer text
        """
        if self.model is None:
            raise RuntimeError("Model is not initialized.")

        # Preprocess input image
        input_tensor = self.preprocess_image(image)

        # Inference in no_grad mode
        with torch.no_grad():
            logits = self.model(input_tensor)  # Shape: (1, 7)
            probabilities = torch.softmax(logits, dim=1)  # Shape: (1, 7)

        logits_np = logits.squeeze(0).cpu().numpy()
        probs_np = probabilities.squeeze(0).cpu().numpy()

        # Class-ordered mapping
        ordered_classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
        raw_logits_dict = {c: float(logits_np[CLASS_MAP[c]]) for c in ordered_classes}
        probs_dict = {c: float(probs_np[CLASS_MAP[c]]) for c in ordered_classes}

        # Top predicted class
        top_idx = int(np.argmax(probs_np))
        predicted_dx = INDEX_TO_CLASS[top_idx]
        confidence = float(probs_np[top_idx])

        # Clinical Triage Stratification
        p_mel = probs_dict["mel"]
        p_bcc = probs_dict["bcc"]
        p_akiec = probs_dict["akiec"]
        total_malignancy_prob = p_mel + p_bcc + p_akiec

        # Determine clinical risk tier
        if predicted_dx in ("mel", "bcc") or p_mel >= MELANOMA_RECALL_THRESHOLD:
            risk_tier = "High Risk"
            severity = "danger"
            urgency = "Urgent Dermatologist Referral Required"
            if p_mel >= MELANOMA_RECALL_THRESHOLD and predicted_dx != "mel":
                action = (
                    f"Warning: Significant Melanoma probability detected ({p_mel*100:.1f}%). "
                    "Prompt in-person clinical examination and excisional biopsy strongly advised."
                )
            else:
                action = RISK_MAPPING[predicted_dx]["action"]
        elif predicted_dx == "akiec" or total_malignancy_prob >= MALIGNANCY_COMBINED_THRESHOLD:
            risk_tier = "Medium Risk"
            severity = "warning"
            urgency = "Clinical Evaluation & Monitoring Recommended"
            action = RISK_MAPPING["akiec"]["action"]
        else:
            risk_tier = "Low Risk"
            severity = "success"
            urgency = "Routine Care / Observation"
            action = RISK_MAPPING[predicted_dx]["action"]

        result = {
            "predicted_class": predicted_dx,
            "predicted_name": CLASS_NAMES[predicted_dx],
            "confidence": confidence,
            "confidence_percentage": round(confidence * 100, 2),
            "description": CLASS_DESCRIPTIONS[predicted_dx],
            "raw_logits": raw_logits_dict,
            "probabilities": probs_dict,
            "ordered_probabilities": [
                {
                    "code": c,
                    "name": CLASS_NAMES[c],
                    "probability": probs_dict[c],
                    "percentage": round(probs_dict[c] * 100, 2),
                    "risk_tier": RISK_MAPPING[c]["tier"]
                }
                for c in ordered_classes
            ],
            "risk_assessment": {
                "tier": risk_tier,
                "severity": severity,
                "urgency": urgency,
                "action": action,
                "melanoma_probability": round(p_mel * 100, 2),
                "total_malignant_risk": round(total_malignancy_prob * 100, 2),
            },
            "medical_disclaimer": MEDICAL_DISCLAIMER,
        }

        return result


def predict_skin_lesion(
    image: Union[str, Path, Image.Image],
    checkpoint_path: Optional[Union[str, Path]] = None,
) -> Dict:
    """
    Convenience function for standalone prediction.
    """
    predictor = SkinLesionPredictor(checkpoint_path=checkpoint_path)
    return predictor.predict(image)


if __name__ == "__main__":
    print("Inference module loaded.")
    if TORCH_AVAILABLE:
        print(f"CUDA Available: {torch.cuda.is_available()}")
        print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    else:
        print("PyTorch not installed yet.")
