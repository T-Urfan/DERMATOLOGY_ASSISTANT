"""
Data loading and validation module for HAM10000 skin lesion dataset.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar, Sarim Saeed, Taaha Urfan
"""

import os
import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd
from PIL import Image

try:
    from src.config import (
        RAW_DATA_DIR,
        RAW_METADATA_CSV,
        CLASS_MAP,
        CLASS_NAMES,
    )
except ImportError:
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from src.config import (
        RAW_DATA_DIR,
        RAW_METADATA_CSV,
        CLASS_MAP,
        CLASS_NAMES,
    )

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def detect_csv_delimiter(file_path: Union[str, Path]) -> str:
    """
    Detect whether a metadata file is separated by commas, tabs, or semicolons.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline()
        if "\t" in first_line:
            return "\t"
        elif ";" in first_line:
            return ";"
        elif "," in first_line:
            return ","
        # Default fallback
        sniffer = csv.Sniffer()
        try:
            dialect = sniffer.sniff(first_line)
            return dialect.delimiter
        except Exception:
            return ","


def find_image_files(base_dirs: Optional[List[Union[str, Path]]] = None) -> Dict[str, Path]:
    """
    Recursively scan directories to find all image files and index them by image ID.
    Supports .jpg, .jpeg, .png (case-insensitive).
    
    Returns:
        dict: Mapping from image_id (e.g. 'ISIC_0027419') to its Path.
    """
    if base_dirs is None:
        base_dirs = [
            RAW_DATA_DIR,
            RAW_DATA_DIR / "images",
            RAW_DATA_DIR / "HAM10000_images_part_1",
            RAW_DATA_DIR / "HAM10000_images_part_2",
            RAW_DATA_DIR / "ISIC2018_Task3_Training_Input",
            RAW_DATA_DIR.parent / "samples",
        ]

    image_map = {}
    valid_extensions = {".jpg", ".jpeg", ".png"}

    for dir_path in base_dirs:
        dir_path = Path(dir_path)
        if not dir_path.exists():
            continue

        for ext in valid_extensions:
            # Search both uppercase and lowercase extensions
            for p in dir_path.rglob(f"*{ext}"):
                img_id = p.stem.strip()
                if img_id not in image_map:
                    image_map[img_id] = p.resolve()
            for p in dir_path.rglob(f"*{ext.upper()}"):
                img_id = p.stem.strip()
                if img_id not in image_map:
                    image_map[img_id] = p.resolve()

    logger.info(f"Discovered {len(image_map)} distinct image files across scanned directories.")
    return image_map


def load_raw_metadata(metadata_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    Load raw HAM10000 metadata CSV/tab file into a sanitized pandas DataFrame.
    """
    if metadata_path is None:
        metadata_path = RAW_METADATA_CSV

    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata CSV not found at {metadata_path}. Please place HAM10000_metadata.csv in {RAW_DATA_DIR}"
        )

    delimiter = detect_csv_delimiter(metadata_path)
    df = pd.read_csv(metadata_path, sep=delimiter, quotechar='"')

    # Standardize column names to lowercase and stripped
    df.columns = [c.strip().lower() for c in df.columns]

    # Required HAM10000 columns
    expected_cols = {"lesion_id", "image_id", "dx"}
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Metadata file is missing mandatory columns: {missing_cols}")

    # Strip whitespace from string columns
    for str_col in ["lesion_id", "image_id", "dx"]:
        if str_col in df.columns:
            df[str_col] = df[str_col].astype(str).str.strip()

    # Normalize diagnosis codes to lowercase
    df["dx"] = df["dx"].str.lower()

    return df


def validate_image_file(image_path: Union[str, Path]) -> Tuple[bool, Optional[str], Optional[Tuple[int, int]]]:
    """
    Validate that an image file exists, is readable by PIL, and is non-empty.
    
    Returns:
        (is_valid, error_message, (width, height))
    """
    path = Path(image_path)
    if not path.exists():
        return False, "File does not exist", None
    if path.stat().st_size == 0:
        return False, "Empty file (0 bytes)", None

    try:
        with Image.open(path) as img:
            img.verify()
        # Open again for reading size after verify
        with Image.open(path) as img:
            size = img.size
            mode = img.mode
            return True, None, size
    except Exception as e:
        return False, f"Corrupted image: {str(e)}", None


def load_dataset(
    metadata_path: Optional[Union[str, Path]] = None,
    image_dirs: Optional[List[Union[str, Path]]] = None,
    validate_files: bool = True
) -> Tuple[pd.DataFrame, Dict]:
    """
    Complete dataset loader that combines metadata and image file discovery.
    
    Returns:
        df (pd.DataFrame): Augmented metadata with 'image_path', 'image_exists', 'class_name'
        summary (dict): Ingestion metrics and validation statistics
    """
    df = load_raw_metadata(metadata_path)
    image_map = find_image_files(image_dirs)

    # Detect duplicate image_ids in metadata
    duplicate_count = df.duplicated(subset=["image_id"]).sum()
    if duplicate_count > 0:
        logger.warning(f"Found {duplicate_count} duplicate image_id entries in metadata!")

    # Map image paths
    df["image_path"] = df["image_id"].map(lambda x: str(image_map[x]) if x in image_map else None)
    df["image_exists"] = df["image_path"].notna()

    # Map full clinical class names
    df["class_name"] = df["dx"].map(CLASS_NAMES)
    df["class_idx"] = df["dx"].map(CLASS_MAP)

    # Validate image integrity if requested
    corrupt_count = 0
    if validate_files:
        existing_indices = df[df["image_exists"]].index
        for idx in existing_indices:
            p = df.loc[idx, "image_path"]
            valid, err, size = validate_image_file(p)
            if not valid:
                logger.warning(f"Image validation failed for {p}: {err}")
                df.loc[idx, "image_exists"] = False
                corrupt_count += 1

    total_records = len(df)
    total_images_found = int(df["image_exists"].sum())
    missing_images_count = total_records - total_images_found
    unmatched_images_count = len(set(image_map.keys()) - set(df["image_id"]))

    summary = {
        "total_metadata_records": total_records,
        "total_unique_lesions": int(df["lesion_id"].nunique()),
        "total_images_on_disk": len(image_map),
        "total_usable_matched_images": total_images_found,
        "missing_images_count": missing_images_count,
        "unmatched_images_count": unmatched_images_count,
        "duplicate_records_count": int(duplicate_count),
        "corrupted_images_count": corrupt_count,
        "class_distribution": df["dx"].value_counts().to_dict(),
    }

    logger.info(
        f"Dataset Ingestion Complete: {total_records} metadata records, "
        f"{total_images_found} usable images found on disk, {missing_images_count} missing."
    )

    return df, summary


if __name__ == "__main__":
    df, summary = load_dataset()
    print("\n--- DATASET INGESTION SUMMARY ---")
    for k, v in summary.items():
        print(f"  {k}: {v}")
