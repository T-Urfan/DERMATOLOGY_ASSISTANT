"""
Package Clean Final University Submission ZIP Archive.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import os
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_OUT = PROJECT_ROOT / "Dermatology_Assistant_Final_Submission.zip"

EXCLUDE_PATTERNS = [
    ".venv", "venv", "env", "__pycache__", ".git", ".pytest_cache",
    ".ipynb_checkpoints", ".DS_Store", "Thumbs.db", ".zip", ".tar.gz",
    "HAM10000_images_part_1", "HAM10000_images_part_2", "images"
]


def should_exclude(file_path: Path) -> bool:
    path_str = str(file_path).replace("\\", "/")
    for pat in EXCLUDE_PATTERNS:
        if pat in path_str:
            return True
    return False


def build_submission_zip():
    print(f"Building final submission package: {ZIP_OUT.name}...")
    file_count = 0
    total_uncompressed_bytes = 0

    with zipfile.ZipFile(ZIP_OUT, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(PROJECT_ROOT):
            # Prune excluded directories in-place
            dirs[:] = [d for d in dirs if not should_exclude(Path(root) / d)]
            
            for f in files:
                f_path = Path(root) / f
                if should_exclude(f_path):
                    continue
                if f_path == ZIP_OUT:
                    continue

                rel_path = f_path.relative_to(PROJECT_ROOT)
                zipf.write(f_path, arcname=str(rel_path))
                file_count += 1
                total_uncompressed_bytes += f_path.stat().st_size

    zip_size_mb = ZIP_OUT.stat().st_size / (1024 * 1024)
    raw_size_mb = total_uncompressed_bytes / (1024 * 1024)

    print("\n" + "=" * 80)
    print("FINAL SUBMISSION ZIP ARCHIVE GENERATED SUCCESSFULLY")
    print("=" * 80)
    print(f"Archive Path:       {ZIP_OUT}")
    print(f"Total Files Added:  {file_count:,}")
    print(f"Uncompressed Size:  {raw_size_mb:.2f} MB")
    print(f"Compressed Size:    {zip_size_mb:.2f} MB")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    build_submission_zip()
