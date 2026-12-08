"""
NeuroScan AI - Export Genuine Validation MRI Sample for Live Testing
Exports validation sample 10.npy (Patient ID 101016, Meningioma) to docs/integration_samples/validation_meningioma.png
without modifying the original .npy file or applying model-specific ImageNet normalization.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

def main():
    base_dir = Path(__file__).resolve().parent.parent
    source_path = base_dir / "data" / "processed" / "images" / "10.npy"
    manifest_path = base_dir / "data" / "processed" / "manifest.csv"
    splits_path = base_dir / "data" / "processed" / "splits.json"
    output_dir = base_dir / "docs" / "integration_samples"
    output_path = output_dir / "validation_meningioma.png"

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify against manifest.csv
    manifest_df = pd.read_csv(manifest_path)
    sample_row = manifest_df[manifest_df["file_name"] == "10.mat"]
    if sample_row.empty:
        raise ValueError("10.mat / 10.npy not found in manifest.csv")
    row = sample_row.iloc[0]

    patient_id = str(row["patient_id"])
    split = str(row["split"])
    expected_class = str(row["label_name"]).capitalize()

    # 2. Verify against splits.json
    with open(splits_path, "r") as f:
        splits_data = json.load(f)
    val_patients = splits_data["splits"]["val_patients"]
    train_patients = splits_data["splits"]["train_patients"]
    test_patients = splits_data["splits"]["test_patients"]

    assert split == "val", f"Sample split is '{split}', expected 'val'"
    assert patient_id in val_patients, f"Patient {patient_id} not in val_patients"
    assert patient_id not in train_patients, f"LEAKAGE DETECTED: Patient {patient_id} in train_patients"
    assert patient_id not in test_patients, f"LEAKAGE DETECTED: Patient {patient_id} in test_patients"

    # 3. Load original processed NumPy image without modifying it
    original_npy = np.load(source_path)
    h, w = original_npy.shape[:2]
    img_min = float(original_npy.min())
    img_max = float(original_npy.max())

    # 4. Convert to viewable grayscale PNG without model-specific ImageNet normalization
    # Min-max scaling to [0, 1] then [0, 255] uint8 preserving grayscale and spatial orientation
    if img_max > img_min:
        norm_img = (original_npy - img_min) / (img_max - img_min)
    else:
        norm_img = np.zeros_like(original_npy)

    uint8_img = np.clip(norm_img * 255.0, 0, 255).astype(np.uint8)

    # Convert to PIL Grayscale ('L') and save as PNG
    pil_img = Image.fromarray(uint8_img, mode="L")
    pil_img.save(output_path, format="PNG")

    # 5. Confirm PNG exists and can be opened
    assert output_path.exists(), f"Output file {output_path} does not exist"
    reopened = Image.open(output_path)
    reopened.verify()

    with Image.open(output_path) as verify_img:
        verified_dims = verify_img.size  # (width, height)
        verified_mode = verify_img.mode

    # 6. Print required details
    print("=" * 60)
    print("NeuroScan AI - Validation Sample Preparation Details")
    print("=" * 60)
    print(f"Source Path:       {source_path}")
    print(f"Output Path:       {output_path}")
    print(f"Patient ID:        {patient_id}")
    print(f"Split:             {split}")
    print(f"Image Dimensions:  {h}x{w} (PIL size: {verified_dims[0]}x{verified_dims[1]}, mode: {verified_mode})")
    print(f"Expected Class:    {expected_class}")
    print(f"File Size:         {output_path.stat().st_size} bytes")
    print(f"Zero Leakage:      Verified (Patient {patient_id} exclusively in 'val_patients')")
    print("=" * 60)

if __name__ == "__main__":
    main()
