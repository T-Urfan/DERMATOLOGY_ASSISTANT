"""
PyTorch Dataset and DataLoader implementations for HAM10000.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar, Sarim Saeed, Taaha Urfan
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from PIL import Image

try:
    from src.config import (
        CLASS_MAP,
        INDEX_TO_CLASS,
        CLASS_NAMES,
        BATCH_SIZE,
    )
    from src.preprocessing import get_transforms, preprocess_numpy, validate_image_quality
except ImportError:
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from src.config import (
        CLASS_MAP,
        INDEX_TO_CLASS,
        CLASS_NAMES,
        BATCH_SIZE,
    )
    from src.preprocessing import get_transforms, preprocess_numpy, validate_image_quality

# Check for PyTorch availability
try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
    BASE_DATASET_CLASS = Dataset
except ImportError:
    TORCH_AVAILABLE = False
    BASE_DATASET_CLASS = object


class HAM10000Dataset(BASE_DATASET_CLASS):
    """
    PyTorch Dataset wrapper for the HAM10000 Skin Lesion dataset.
    """
    def __init__(
        self,
        dataframe: Union[pd.DataFrame, str, Path],
        transform=None,
        is_training: bool = False,
        allow_missing_fallback: bool = False,
    ):
        """
        Args:
            dataframe: pd.DataFrame or path to split CSV.
            transform: Callable transform (torchvision transforms or custom).
            is_training: Whether this dataset is used for training (affects fallback transforms).
            allow_missing_fallback: If False (default), raise FileNotFoundError when an image file
                is missing on disk instead of silently returning an all-zero tensor.
        """
        if isinstance(dataframe, (str, Path)):
            self.df = pd.read_csv(dataframe)
        else:
            self.df = dataframe.copy().reset_index(drop=True)

        self.is_training = is_training
        self.allow_missing_fallback = allow_missing_fallback

        # Set transforms
        if transform is not None:
            self.transform = transform
        elif TORCH_AVAILABLE:
            self.transform = get_transforms("train" if is_training else "eval")
        else:
            self.transform = None

        # Verify columns
        if "dx" not in self.df.columns or "image_id" not in self.df.columns:
            raise ValueError("Dataset DataFrame must contain 'image_id' and 'dx' columns.")

        # Precompute label indices
        self.df["class_idx"] = self.df["dx"].map(CLASS_MAP)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_id = row["image_id"]
        lesion_id = row.get("lesion_id", "UNKNOWN")
        dx = row["dx"]
        label = int(row["class_idx"])
        image_path = row.get("image_path", None)

        # Attempt loading image from file path
        img = None
        if isinstance(image_path, (str, Path)) and str(image_path).strip() and Path(image_path).exists():
            try:
                img = Image.open(image_path).convert("RGB")
            except Exception:
                img = None

        # If image cannot be read or path does not exist, fail loudly unless explicitly allowed
        if img is None:
            if not self.allow_missing_fallback:
                raise FileNotFoundError(
                    f"Image file not found or unreadable for image_id='{image_id}' "
                    f"(image_path='{image_path}'). Refusing to substitute blank zero-tensors."
                )
            np_arr = np.zeros((3, 224, 224), dtype=np.float32)
            if TORCH_AVAILABLE:
                tensor = torch.from_numpy(np_arr)
            else:
                tensor = np_arr
        else:
            if self.transform is not None:
                tensor = self.transform(img)
            else:
                tensor = preprocess_numpy(img)
                if TORCH_AVAILABLE:
                    tensor = torch.from_numpy(tensor)

        meta = {
            "image_id": image_id,
            "lesion_id": lesion_id,
            "dx": dx,
            "class_name": CLASS_NAMES.get(dx, "Unknown"),
            "has_real_image": img is not None,
        }

        return tensor, label, meta


def compute_class_weights(df: pd.DataFrame, method: str = "balanced") -> Dict[str, Union[np.ndarray, List[float]]]:
    """
    Compute mathematically justified class weights to mitigate severe class imbalance.
    
    Formula:
        w_c = N / (C * N_c)
        where:
          N = Total number of training samples
          C = Number of classes (7)
          N_c = Number of samples belonging to class c
          
    Args:
        df (pd.DataFrame): Training set metadata.
        method (str): Weighting scheme ('balanced' or 'smoothed').
        
    Returns:
        dict: Mapping of class_idx and dx to weights, plus numpy array and PyTorch tensor.
    """
    total_samples = len(df)
    class_counts = df["dx"].value_counts().to_dict()
    num_classes = len(CLASS_MAP)

    weights_by_dx = {}
    weights_array = np.zeros(num_classes, dtype=np.float32)

    for dx, idx in CLASS_MAP.items():
        count = class_counts.get(dx, 0)
        if count == 0:
            weight = 1.0
        else:
            if method == "balanced":
                # Standard scikit-learn 'balanced' inverse frequency
                weight = float(total_samples / (num_classes * count))
            elif method == "smoothed":
                # Square-root smoothed inverse frequency (less aggressive)
                weight = float(np.sqrt(total_samples / (num_classes * count)))
            else:
                raise ValueError(f"Unknown class weight method: {method}")

        weights_by_dx[dx] = round(weight, 4)
        weights_array[idx] = weight

    # Normalize weights so mean equals 1.0 for numerical gradient stability
    weights_array = weights_array / np.mean(weights_array)

    result = {
        "weights_by_dx": weights_by_dx,
        "weights_array": weights_array.tolist(),
        "torch_tensor": torch.tensor(weights_array, dtype=torch.float32) if TORCH_AVAILABLE else None,
    }

    return result


def get_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = BATCH_SIZE,
    num_workers: int = 0,
) -> Tuple[Optional[object], Optional[object], Optional[object]]:
    """
    Factory creating PyTorch DataLoaders for train, validation, and test sets.
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required to build DataLoaders.")

    train_ds = HAM10000Dataset(train_df, is_training=True)
    val_ds = HAM10000Dataset(val_df, is_training=False)
    test_ds = HAM10000Dataset(test_df, is_training=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    from src.data_loader import load_dataset
    df, _ = load_dataset()
    weights_info = compute_class_weights(df)
    print("Computed Inverse-Frequency Class Weights:")
    for dx, w in weights_info["weights_by_dx"].items():
        print(f"  {dx:<6} ({CLASS_NAMES[dx]:<45}): weight = {w}")
