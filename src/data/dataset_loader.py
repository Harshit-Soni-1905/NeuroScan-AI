"""
NeuroScan AI - Dataset Loader
Scans all .mat files in data/raw/mat_files/, parses each one using BrainTumorMatParser,
builds a DataFrame manifest, and saves it to data/processed/.
"""

import os
import sys
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from src.data.mat_parser import BrainTumorMatParser
except ModuleNotFoundError:
    from mat_parser import BrainTumorMatParser

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = BASE_DIR / "data" / "raw" / "mat_files"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

def build_manifest(mat_dir=None, processed_dir=None):
    """
    Scan mat_dir for all .mat files, parse each one, and return a pandas DataFrame manifest.
    Also saves per-file image arrays as .npy files in processed/images/ for fast loading.
    """
    mat_dir = Path(mat_dir) if mat_dir else RAW_DIR
    processed_dir = Path(processed_dir) if processed_dir else PROCESSED_DIR

    images_dir = processed_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    mat_files = sorted(mat_dir.glob("*.mat"))
    total = len(mat_files)
    logging.info(f"Found {total} .mat files in {mat_dir}")

    records = []
    failed = []

    for mat_path in tqdm(mat_files, desc="Parsing .mat files"):
        try:
            parsed = BrainTumorMatParser.parse_file(mat_path)

            npy_path = images_dir / (mat_path.stem + ".npy")
            np.save(str(npy_path), parsed["image"])

            mask_npy = images_dir / (mat_path.stem + "_mask.npy")
            np.save(str(mask_npy), parsed["mask"])

            records.append({
                "file_name": parsed["file_name"],
                "image_path": str(npy_path.relative_to(BASE_DIR)),
                "mask_path": str(mask_npy.relative_to(BASE_DIR)),
                "label": parsed["label"],
                "label_name": parsed["label_name"],
                "patient_id": parsed["patient_id"],
                "height": parsed["height"],
                "width": parsed["width"],
                "min_val": parsed["min_val"],
                "max_val": parsed["max_val"],
                "mean_val": parsed["mean_val"],
                "split": None
            })

        except Exception as e:
            logging.warning(f"FAILED to parse {mat_path.name}: {e}")
            failed.append({"file_name": mat_path.name, "error": str(e)})

    df = pd.DataFrame(records)
    manifest_path = processed_dir / "manifest.csv"
    df.to_csv(manifest_path, index=False)
    logging.info(f"Manifest saved to {manifest_path} ({len(df)} entries)")

    if failed:
        fail_path = processed_dir / "failed_files.json"
        with open(fail_path, "w") as f:
            json.dump(failed, f, indent=2)
        logging.warning(f"{len(failed)} files failed to parse. See {fail_path}")

    return df, failed

def load_manifest(processed_dir=None):
    """Load an already-built manifest CSV."""
    processed_dir = Path(processed_dir) if processed_dir else PROCESSED_DIR
    manifest_path = processed_dir / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}. Run build_manifest() first.")
    return pd.read_csv(manifest_path)

if __name__ == "__main__":
    df, failed = build_manifest()
    print(f"\n=== Dataset Manifest Summary ===")
    print(f"Total successfully parsed: {len(df)}")
    print(f"Total failed:              {len(failed)}")
    print(f"Unique patients:           {df['patient_id'].nunique()}")
    print(f"\nClass distribution:")
    print(df.groupby('label_name').size().to_string())
