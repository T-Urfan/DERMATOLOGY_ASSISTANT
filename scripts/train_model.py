"""
Master Training Script for Dermatology Assistant MobileNetV2 Model.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar, Sarim Saeed, Taaha Urfan
"""

import sys
import argparse
import logging
from pathlib import Path
import pandas as pd

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    TRAIN_METADATA_CSV,
    VAL_METADATA_CSV,
    BATCH_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    PATIENCE,
    RANDOM_SEED,
)
from src.train import DermatologyTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("train_model")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train MobileNetV2 for Skin Lesion Classification")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size for training and validation")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Total number of training epochs")
    parser.add_argument("--stage1_epochs", type=int, default=None, help="Epochs for Stage 1 head tuning")
    parser.add_argument("--stage2_epochs", type=int, default=None, help="Epochs for Stage 2 fine-tuning")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Base learning rate")
    parser.add_argument("--patience", type=int, default=PATIENCE, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default=None, help="Device ('cuda' or 'cpu')")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional max train samples for rapid CPU/dev training")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint if available")
    return parser.parse_args()


def main():
    args = parse_arguments()
    logger.info("Starting Dermatology Assistant Model Training Pipeline...")

    # Verify split metadata existence
    if not TRAIN_METADATA_CSV.exists() or not VAL_METADATA_CSV.exists():
        logger.error(
            "Split metadata missing! Run 'python scripts/prepare_dataset.py' first."
        )
        sys.exit(1)

    train_df = pd.read_csv(TRAIN_METADATA_CSV)
    val_df = pd.read_csv(VAL_METADATA_CSV)

    if args.max_samples and len(train_df) > args.max_samples:
        logger.info(f"Subsampling train set to {args.max_samples} samples for rapid CPU execution...")
        train_ratio = args.max_samples / len(train_df)
        sub_train = [
            grp.sample(max(1, int(len(grp) * train_ratio)), random_state=args.seed)
            for _, grp in train_df.groupby("dx")
        ]
        train_df = pd.concat(sub_train).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

        val_samples = max(70, int(args.max_samples * 0.2))
        val_ratio = val_samples / len(val_df)
        sub_val = [
            grp.sample(max(1, int(len(grp) * val_ratio)), random_state=args.seed)
            for _, grp in val_df.groupby("dx")
        ]
        val_df = pd.concat(sub_val).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    logger.info(f"Loaded train metadata: {len(train_df):,} samples across 7 classes.")
    logger.info(f"Loaded val metadata:   {len(val_df):,} samples across 7 classes.")

    # Calculate epochs per stage
    total_epochs = args.epochs
    if args.stage1_epochs is not None and args.stage2_epochs is not None:
        stage1 = args.stage1_epochs
        stage2 = args.stage2_epochs
    else:
        stage1 = max(1, total_epochs // 2)
        stage2 = total_epochs - stage1

    logger.info(f"Training Plan: Stage 1 = {stage1} epochs | Stage 2 = {stage2} epochs (Total: {total_epochs})")

    # Initialize Trainer
    trainer = DermatologyTrainer(
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_epochs=total_epochs,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
    )

    # Execute training
    results = trainer.train(
        train_df=train_df,
        val_df=val_df,
        stage1_epochs=stage1,
        stage2_epochs=stage2,
        resume_checkpoint=args.resume,
    )

    print("\n" + "="*80)
    print("TRAINING PIPELINE COMPLETED")
    print("="*80)
    print(f"Total Duration:          {results['total_duration_sec']} seconds")
    print(f"Completed Epochs:        {results['completed_epochs']}")
    print(f"Best Validation Macro F1:{results['best_val_macro_f1']:.4f}")
    print(f"Best Model Checkpoint:   {results['best_checkpoint_path']}")
    print(f"Training History CSV:    {results['history_csv_path']}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
