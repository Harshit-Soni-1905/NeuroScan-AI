"""
NeuroScan AI - Patient-Level Dataset Splitting
Performs strict patient-level splitting (70% train, 15% val, 15% test) to prevent data leakage.
Ensures zero patient overlap between train, validation, and test sets.
"""

import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

def split_dataset(manifest_df=None, test_size=0.15, val_size=0.15, random_seed=42, save_outputs=True):
    """
    Splits the dataset strictly by patient_id into train, val, and test sets.
    Validates zero patient overlap across splits.
    Updates the manifest DataFrame with a 'split' column and saves splits.json.
    """
    if manifest_df is None:
        manifest_path = PROCESSED_DIR / "manifest.csv"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        manifest_df = pd.read_csv(manifest_path)

    if "patient_id" not in manifest_df.columns:
        raise KeyError("patient_id column missing from manifest! Cannot perform patient-level split.")

    invalid_pids = manifest_df[manifest_df["patient_id"].isna() | (manifest_df["patient_id"] == "UNKNOWN")]
    if len(invalid_pids) > 0:
        logging.warning(f"Found {len(invalid_pids)} records with missing/UNKNOWN patient_id!")

    patient_class_map = manifest_df.groupby("patient_id")["label"].agg(lambda x: x.mode()[0])
    patients = patient_class_map.index.values
    patient_labels = patient_class_map.values

    total_patients = len(patients)
    logging.info(f"Total unique patients: {total_patients}")

    train_val_patients, test_patients, train_val_y, test_y = train_test_split(
        patients,
        patient_labels,
        test_size=test_size,
        random_state=random_seed,
        stratify=patient_labels
    )

    relative_val_size = val_size / (1.0 - test_size)
    train_patients, val_patients, _, _ = train_test_split(
        train_val_patients,
        train_val_y,
        test_size=relative_val_size,
        random_state=random_seed,
        stratify=train_val_y
    )

    train_pids = set(train_patients)
    val_pids = set(val_patients)
    test_pids = set(test_patients)

    # CRITICAL LEAKAGE VERIFICATION: Assert zero patient overlap
    overlap_train_val = train_pids.intersection(val_pids)
    overlap_train_test = train_pids.intersection(test_pids)
    overlap_val_test = val_pids.intersection(test_pids)

    assert len(overlap_train_val) == 0, f"DATA LEAKAGE: Patient overlap between train and val: {overlap_train_val}"
    assert len(overlap_train_test) == 0, f"DATA LEAKAGE: Patient overlap between train and test: {overlap_train_test}"
    assert len(overlap_val_test) == 0, f"DATA LEAKAGE: Patient overlap between val and test: {overlap_val_test}"

    logging.info("Patient-level split integrity verified: ZERO patient overlap across all sets!")

    def assign_split(pid):
        if pid in train_pids:
            return "train"
        elif pid in val_pids:
            return "val"
        elif pid in test_pids:
            return "test"
        return "unassigned"

    manifest_df["split"] = manifest_df["patient_id"].apply(assign_split)

    if save_outputs:
        manifest_path = PROCESSED_DIR / "manifest.csv"
        manifest_df.to_csv(manifest_path, index=False)

    splits_summary = {
        "random_seed": random_seed,
        "patient_counts": {
            "total": total_patients,
            "train": len(train_pids),
            "val": len(val_pids),
            "test": len(test_pids)
        },
        "image_counts": {
            "total": len(manifest_df),
            "train": int((manifest_df["split"] == "train").sum()),
            "val": int((manifest_df["split"] == "val").sum()),
            "test": int((manifest_df["split"] == "test").sum())
        },
        "splits": {
            "train_patients": sorted([str(p) for p in train_pids]),
            "val_patients": sorted([str(p) for p in val_pids]),
            "test_patients": sorted([str(p) for p in test_pids])
        }
    }

    if save_outputs:
        splits_file = PROCESSED_DIR / "splits.json"
        with open(splits_file, "w") as f:
            json.dump(splits_summary, f, indent=2)
        logging.info(f"Splits saved to {splits_file}")
    return manifest_df, splits_summary

if __name__ == "__main__":
    split_dataset()
