"""
Training engine and transfer learning pipeline for Skin Lesion Classification.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar, Sarim Saeed, Taaha Urfan
"""

import os
import sys
import time
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

# Ensure project root is accessible
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_MAP,
    INDEX_TO_CLASS,
    CLASS_NAMES,
    TRAIN_METADATA_CSV,
    VAL_METADATA_CSV,
    TEST_METADATA_CSV,
    MODELS_DIR,
    BEST_MODEL_CHECKPOINT,
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    NUM_EPOCHS,
    PATIENCE,
    RANDOM_SEED,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("trainer")

# Check PyTorch availability
try:
    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 7) -> Dict[str, float]:
    """
    Compute multi-class accuracy and Macro Precision, Recall, and F1-score.
    Pure NumPy implementation ensuring zero dependency on external packages.
    """
    total = len(y_true)
    if total == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "macro_precision": 0.0, "macro_recall": 0.0}

    accuracy = float(np.mean(y_true == y_pred))

    f1_list, prec_list, rec_list = [], [], []

    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        f1_list.append(f1)
        prec_list.append(precision)
        rec_list.append(recall)

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(np.mean(f1_list)), 4),
        "macro_precision": round(float(np.mean(prec_list)), 4),
        "macro_recall": round(float(np.mean(rec_list)), 4),
    }


class EarlyStopping:
    """
    Early stopping monitor tracking validation Macro F1-score.
    """
    def __init__(self, patience: int = PATIENCE, min_delta: float = 1e-4, mode: str = "max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = -float("inf") if mode == "max" else float("inf")
        self.early_stop = False

    def __call__(self, current_score: float) -> bool:
        if self.mode == "max":
            improved = current_score > (self.best_score + self.min_delta)
        else:
            improved = current_score < (self.best_score - self.min_delta)

        if improved:
            self.best_score = current_score
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False


class DermatologyTrainer:
    """
    Comprehensive training and evaluation pipeline for MobileNetV2.
    """
    def __init__(
        self,
        batch_size: int = BATCH_SIZE,
        learning_rate: float = LEARNING_RATE,
        num_epochs: int = NUM_EPOCHS,
        patience: int = PATIENCE,
        seed: int = RANDOM_SEED,
        device: Optional[str] = None,
        checkpoint_dir: Optional[Union[str, Path]] = None,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required to run DermatologyTrainer.")

        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.patience = patience
        self.seed = seed

        # Set reproducible seeds
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Device determination
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else MODELS_DIR
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_model_path = self.checkpoint_dir / "best_model.pth"
        self.latest_checkpoint_path = self.checkpoint_dir / "latest_checkpoint.pth"

        logger.info(f"Initialized DermatologyTrainer on device: {self.device} (Seed: {seed})")

    def train_epoch(
        self,
        model: nn.Module,
        train_loader,
        criterion: nn.Module,
        optimizer,
    ) -> Tuple[float, Dict[str, float]]:
        model.train()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        for batch_idx, (images, targets, meta) in enumerate(train_loader):
            images = images.to(self.device)
            targets = targets.to(self.device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()

            # Gradient clipping for numerical stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())

        epoch_loss = total_loss / len(train_loader.dataset)
        metrics = calculate_metrics(np.array(all_targets), np.array(all_preds))
        return epoch_loss, metrics

    def validate_epoch(
        self,
        model: nn.Module,
        val_loader,
        criterion: nn.Module,
    ) -> Tuple[float, Dict[str, float]]:
        model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for images, targets, meta in val_loader:
                images = images.to(self.device)
                targets = targets.to(self.device)

                outputs = model(images)
                loss = criterion(outputs, targets)

                total_loss += loss.item() * images.size(0)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(targets.cpu().numpy())

        epoch_loss = total_loss / len(val_loader.dataset)
        metrics = calculate_metrics(np.array(all_targets), np.array(all_preds))
        return epoch_loss, metrics

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        stage1_epochs: int = 5,
        stage2_epochs: int = 20,
        resume_checkpoint: bool = False,
    ) -> Dict:
        """
        Execute Two-Stage Transfer Learning:
          Stage 1: Frozen backbone (train classifier head only, lr=3e-4).
          Stage 2: Unfreeze full backbone with differential learning rates
                   (features lr=5e-5, classifier head lr=2e-4), smoothed class weights,
                   and label smoothing (0.05).
        """
        from src.model import build_model
        from src.dataset import HAM10000Dataset, compute_class_weights
        from torch.utils.data import DataLoader

        start_time = time.time()
        logger.info(f"Starting Training: {len(train_df)} train images, {len(val_df)} val images.")

        # Compute smoothed inverse-frequency class weights for loss function
        weights_info = compute_class_weights(train_df, method="smoothed")
        class_weights_tensor = torch.tensor(weights_info["weights_array"], dtype=torch.float32).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.05)

        # Build DataLoaders
        train_ds = HAM10000Dataset(train_df, is_training=True)
        val_ds = HAM10000Dataset(val_df, is_training=False)

        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

        # Build Model
        model = build_model(pretrained=True, freeze_backbone=True).to(self.device)
        early_stopping = EarlyStopping(patience=self.patience, mode="max")

        history = []
        start_epoch = 1
        best_val_f1 = 0.0

        # Safe resume mechanism
        if resume_checkpoint and self.latest_checkpoint_path.exists():
            logger.info(f"Resuming training from checkpoint: {self.latest_checkpoint_path}")
            try:
                ckpt = torch.load(self.latest_checkpoint_path, map_location=self.device, weights_only=False)
            except TypeError:
                ckpt = torch.load(self.latest_checkpoint_path, map_location=self.device)
            model.load_state_dict(ckpt["model_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            best_val_f1 = ckpt.get("best_val_f1", 0.0)
            history = ckpt.get("history", [])

        total_epochs = stage1_epochs + stage2_epochs
        optimizer = None
        scheduler = None

        for epoch in range(start_epoch, total_epochs + 1):
            epoch_start = time.time()

            # Stage transition: Switch from Stage 1 (Frozen) to Stage 2 (End-to-End Fine-tuning)
            if epoch <= stage1_epochs:
                stage = "Stage 1 (Head Tuning)"
                if optimizer is None or epoch == 1:
                    model.freeze_backbone()
                    stage1_lr = 3e-4 if self.learning_rate == LEARNING_RATE else self.learning_rate
                    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=stage1_lr, weight_decay=WEIGHT_DECAY)
                    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, stage1_epochs), eta_min=1e-5)
            else:
                stage = "Stage 2 (Fine-Tuning)"
                if optimizer is None or epoch == stage1_epochs + 1:
                    logger.info("Unfreezing full MobileNetV2 backbone with differential learning rates for Stage 2 fine-tuning...")
                    model.unfreeze_backbone()
                    head_lr = self.learning_rate
                    backbone_lr = head_lr * 0.25
                    optimizer = AdamW(
                        [
                            {"params": model.backbone.features.parameters(), "lr": backbone_lr},
                            {"params": model.backbone.classifier.parameters(), "lr": head_lr},
                        ],
                        weight_decay=WEIGHT_DECAY,
                    )
                    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, stage2_epochs), eta_min=1e-6)

            # Train and Validate
            train_loss, train_metrics = self.train_epoch(model, train_loader, criterion, optimizer)
            val_loss, val_metrics = self.validate_epoch(model, val_loader, criterion)
            scheduler.step()

            epoch_duration = round(time.time() - epoch_start, 1)

            record = {
                "epoch": epoch,
                "stage": stage,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": round(train_loss, 4),
                "train_acc": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "val_loss": round(val_loss, 4),
                "val_acc": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_macro_precision": val_metrics["macro_precision"],
                "val_macro_recall": val_metrics["macro_recall"],
                "epoch_duration_sec": epoch_duration,
            }
            history.append(record)

            logger.info(
                f"Epoch [{epoch:02d}/{total_epochs:02d}] ({stage}) | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_metrics['accuracy']:.4f}, F1: {train_metrics['macro_f1']:.4f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_metrics['accuracy']:.4f}, F1: {val_metrics['macro_f1']:.4f} | "
                f"Time: {epoch_duration}s"
            )

            # Check if this is the best model so far based on Validation Macro F1
            is_best = early_stopping(val_metrics["macro_f1"])
            if is_best:
                best_val_f1 = val_metrics["macro_f1"]
                logger.info(f"--> Saved new BEST model checkpoint with Val Macro F1: {best_val_f1:.4f}")
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_f1": best_val_f1,
                        "metrics": val_metrics,
                        "class_map": CLASS_MAP,
                        "metadata": {
                            "architecture": "MobileNetV2",
                            "num_classes": 7,
                            "train_samples": len(train_df),
                            "val_samples": len(val_df),
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        },
                    },
                    self.best_model_path,
                )

            # Save latest checkpoint for safe resume
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_val_f1": best_val_f1,
                    "history": history,
                },
                self.latest_checkpoint_path,
            )

            if early_stopping.early_stop:
                logger.info(f"Early stopping triggered at epoch {epoch}. No validation improvement for {self.patience} epochs.")
                break

        total_duration = round(time.time() - start_time, 1)

        # Save training history CSV
        history_df = pd.DataFrame(history)
        history_csv_path = PROJECT_ROOT / "reports" / "training_history.csv"
        history_csv_path.parent.mkdir(parents=True, exist_ok=True)
        history_df.to_csv(history_csv_path, index=False)
        logger.info(f"Saved complete training history to: {history_csv_path}")

        # Save class mapping and configurations
        self._save_configurations()

        return {
            "total_duration_sec": total_duration,
            "completed_epochs": len(history),
            "best_val_macro_f1": best_val_f1,
            "best_checkpoint_path": str(self.best_model_path),
            "history_csv_path": str(history_csv_path),
        }

    def _save_configurations(self) -> None:
        """
        Save model and preprocessing configuration artifacts.
        """
        # 1. Class mapping JSON
        class_mapping_path = self.checkpoint_dir / "class_mapping.json"
        with open(class_mapping_path, "w", encoding="utf-8") as f:
            json.dump({
                "class_map": CLASS_MAP,
                "index_to_class": INDEX_TO_CLASS,
                "class_names": CLASS_NAMES,
            }, f, indent=2)

        # 2. Model configuration JSON
        model_config_path = self.checkpoint_dir / "model_config.json"
        with open(model_config_path, "w", encoding="utf-8") as f:
            json.dump({
                "model_name": "MobileNetV2",
                "weights": "ImageNet1K_V2_Pretrained",
                "num_classes": 7,
                "in_features": 1280,
                "classifier_head": "Dropout(0.3) -> Linear(1280, 256) -> BatchNorm1d(256) -> ReLU -> Dropout(0.21) -> Linear(256, 7)",
                "loss_function": "CrossEntropyLoss with Smoothed Inverse-Frequency Weights & Label Smoothing (0.05)",
                "optimizer": "AdamW",
                "learning_rate": self.learning_rate,
                "weight_decay": WEIGHT_DECAY,
            }, f, indent=2)

        # 3. Preprocessing configuration JSON
        preproc_config_path = self.checkpoint_dir / "preprocessing_config.json"
        with open(preproc_config_path, "w", encoding="utf-8") as f:
            json.dump({
                "target_image_size": list(IMAGE_SIZE),
                "channels": 3,
                "color_space": "RGB",
                "normalize_mean": NORMALIZE_MEAN,
                "normalize_std": NORMALIZE_STD,
                "training_augmentations": [
                    "RandomHorizontalFlip(p=0.5)",
                    "RandomVerticalFlip(p=0.5)",
                    "RandomRotation(degrees=20)",
                    "ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02)"
                ],
                "evaluation_pipeline": [
                    "Resize(224, 224)",
                    "ToTensor()",
                    "Normalize(mean, std)"
                ]
            }, f, indent=2)

        logger.info("Saved model_config.json, class_mapping.json, and preprocessing_config.json.")


if __name__ == "__main__":
    print("Training engine module loaded.")
    if TORCH_AVAILABLE:
        trainer = DermatologyTrainer()
        print(f"Device configured: {trainer.device}")
    else:
        print("PyTorch pending installation.")
