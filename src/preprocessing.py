"""
Image preprocessing and augmentation module for skin lesion classification.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar, Sarim Saeed, Taaha Urfan
"""

from pathlib import Path
from typing import Tuple, Union, Optional
import numpy as np
from PIL import Image

try:
    from src.config import (
        IMAGE_SIZE,
        NORMALIZE_MEAN,
        NORMALIZE_STD,
    )
except ImportError:
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from src.config import (
        IMAGE_SIZE,
        NORMALIZE_MEAN,
        NORMALIZE_STD,
    )

# Try importing torchvision transforms; provide clean fallback if torch not installed yet
try:
    import torch
    from torchvision import transforms

    TORCH_AVAILABLE = True

    # Training transforms with controlled, dermatologically valid augmentations
    TRAIN_TRANSFORMS = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])

    # Validation and Testing transforms: Strictly deterministic (no random augmentation)
    EVAL_TRANSFORMS = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])

except ImportError:
    TORCH_AVAILABLE = False
    TRAIN_TRANSFORMS = None
    EVAL_TRANSFORMS = None


def get_transforms(split: str = "train"):
    """
    Get appropriate torchvision transform pipeline for a given split.
    
    Args:
        split (str): 'train', 'val', or 'test'
    """
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch and torchvision are required for get_transforms(). "
            "Please install them via 'pip install torch torchvision'."
        )

    split = split.lower().strip()
    if split == "train":
        return TRAIN_TRANSFORMS
    elif split in ("val", "validation", "test", "eval", "inference"):
        return EVAL_TRANSFORMS
    else:
        raise ValueError(f"Unknown split: {split}. Expected 'train', 'val', or 'test'.")


def validate_image_quality(
    image: Union[str, Path, Image.Image, np.ndarray],
    min_resolution: Tuple[int, int] = (64, 64),
    min_variance: float = 10.0,
) -> Tuple[bool, Optional[str], Optional[Image.Image]]:
    """
    Validate image file/object for clinical inference and pipeline ingestion.
    Checks:
      1. Can be opened and decoded as an image.
      2. Has at least min_resolution dimensions.
      3. Is converted cleanly to 3-channel RGB.
      4. Is not a blank, solid-color, or completely corrupted image (variance check).
      
    Returns:
        (is_valid, error_message, pil_rgb_image)
    """
    pil_img = None
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.exists():
            return False, f"Image path does not exist: {path}", None
        if path.stat().st_size == 0:
            return False, f"Empty file (0 bytes): {path}", None
        try:
            pil_img = Image.open(path)
            pil_img.load()
        except Exception as e:
            return False, f"Failed to open image file: {str(e)}", None
    elif isinstance(image, Image.Image):
        pil_img = image
    elif isinstance(image, np.ndarray):
        try:
            if image.dtype != np.uint8:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)
            pil_img = Image.fromarray(image)
        except Exception as e:
            return False, f"Failed to convert numpy array to PIL Image: {str(e)}", None
    else:
        return False, f"Unsupported image input type: {type(image)}", None

    # Verify dimensions
    width, height = pil_img.size
    if width < min_resolution[0] or height < min_resolution[1]:
        return False, f"Resolution too small: {width}x{height} (min: {min_resolution[0]}x{min_resolution[1]})", None

    # Convert to standard 3-channel RGB (handling RGBA alpha transparency gracefully)
    try:
        if pil_img.mode == "RGBA":
            # Composite onto pure white background to prevent dark transparency artifacts
            background = Image.new("RGB", pil_img.size, (255, 255, 255))
            background.paste(pil_img, mask=pil_img.split()[3])
            pil_img = background
        elif pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
    except Exception as e:
        return False, f"Failed to convert image mode {pil_img.mode} to RGB: {str(e)}", None

    # Check color variance to prevent blank or solid black/white frames
    np_img = np.array(pil_img, dtype=np.float32)
    variance = float(np.var(np_img))
    if variance < min_variance:
        return False, f"Image lacks visual features / appears solid or blank (variance: {variance:.2f} < {min_variance})", None

    return True, None, pil_img


def preprocess_numpy(image: Union[str, Path, Image.Image], target_size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """
    Framework-agnostic preprocessing using pure Pillow + NumPy.
    Resizes, converts to RGB, scales to [0, 1], and applies ImageNet normalization.
    Returns:
        np.ndarray with shape (3, target_size[0], target_size[1]) and float32 dtype.
    """
    valid, err, pil_img = validate_image_quality(image)
    if not valid:
        raise ValueError(f"Image preprocessing failed validation: {err}")

    # Resize to target
    resized = pil_img.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.array(resized, dtype=np.float32) / 255.0  # Shape: (H, W, 3)

    # Standard ImageNet normalization: (x - mean) / std
    mean = np.array(NORMALIZE_MEAN, dtype=np.float32)
    std = np.array(NORMALIZE_STD, dtype=np.float32)
    normalized = (arr - mean) / std

    # Transpose from (H, W, C) to PyTorch standard (C, H, W)
    chw = np.transpose(normalized, (2, 0, 1))
    return chw


if __name__ == "__main__":
    print(f"PyTorch available: {TORCH_AVAILABLE}")
    print(f"Target Image Size: {IMAGE_SIZE}")
    print(f"ImageNet Mean: {NORMALIZE_MEAN}")
    print(f"ImageNet Std:  {NORMALIZE_STD}")
    
    # Test blank image rejection
    blank = Image.new("RGB", (224, 224), color=(255, 255, 255))
    valid, err, _ = validate_image_quality(blank)
    print(f"Blank image rejected properly: {not valid} (Reason: {err})")
