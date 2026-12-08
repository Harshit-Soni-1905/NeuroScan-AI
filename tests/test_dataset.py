"""
NeuroScan AI - Dataset Pipeline Unit and Integration Tests
Tests MAT parsing, label mapping, manifest creation, and patient-level split integrity (zero data leakage).
"""

import tempfile
import pytest
import numpy as np
import scipy.io
import pandas as pd
from pathlib import Path

from src.data.mat_parser import BrainTumorMatParser
from src.data.split_dataset import split_dataset

class MockCjData:
    """Mock struct replicating MATLAB cjdata."""
    def __init__(self, image, label, pid, mask=None, border=None):
        self.image = image
        self.label = label
        self.PID = pid
        self.tumorMask = mask if mask is not None else np.zeros_like(image, dtype=np.uint8)
        self.tumorBorder = border if border is not None else np.array([10, 20, 30, 40])

def create_synthetic_mat(file_path, image=None, label=1, pid="TEST_P001"):
    if image is None:
        image = np.random.randint(0, 255, (512, 512), dtype=np.uint16)
    mock = MockCjData(image, label, pid)
    scipy.io.savemat(str(file_path), {"cjdata": mock})

def test_label_mapping():
    """Verify official Figshare label mapping."""
    assert BrainTumorMatParser.LABEL_MAPPING[1] == "meningioma"
    assert BrainTumorMatParser.LABEL_MAPPING[2] == "glioma"
    assert BrainTumorMatParser.LABEL_MAPPING[3] == "pituitary"

def test_mat_parser_valid_file(tmp_path):
    """Test parsing a valid synthetic .mat file."""
    mat_file = tmp_path / "1.mat"
    img = np.ones((512, 512), dtype=np.float32) * 100
    create_synthetic_mat(mat_file, image=img, label=2, pid="PATIENT_99")

    parsed = BrainTumorMatParser.parse_file(mat_file)
    assert parsed["file_name"] == "1.mat"
    assert parsed["label"] == 2
    assert parsed["label_name"] == "glioma"
    assert parsed["patient_id"] == "PATIENT_99"
    assert parsed["height"] == 512
    assert parsed["width"] == 512
    assert parsed["min_val"] == 100.0
    assert parsed["max_val"] == 100.0
    assert parsed["mask"].shape == (512, 512)

def test_mat_parser_missing_file():
    """Test handling of non-existent files."""
    with pytest.raises(FileNotFoundError):
        BrainTumorMatParser.parse_file("non_existent_file.mat")

def test_mat_parser_corrupted_file(tmp_path):
    """Test handling of corrupted .mat files."""
    bad_file = tmp_path / "corrupted.mat"
    with open(bad_file, "w") as f:
        f.write("This is not a valid matlab file")
    with pytest.raises(ValueError):
        BrainTumorMatParser.parse_file(bad_file)

def test_patient_level_split_zero_leakage():
    """Verify that patient-level split guarantees ZERO patient overlap across train/val/test."""
    np.random.seed(42)
    records = []
    patients = [f"P_{i:03d}" for i in range(1, 51)]

    for pid in patients:
        num_slices = np.random.randint(3, 10)
        label = np.random.choice([1, 2, 3])
        label_name = BrainTumorMatParser.LABEL_MAPPING[label]
        for s in range(num_slices):
            records.append({
                "file_name": f"{pid}_slice_{s}.mat",
                "image_path": f"data/processed/images/{pid}_{s}.npy",
                "mask_path": f"data/processed/images/{pid}_{s}_mask.npy",
                "label": label,
                "label_name": label_name,
                "patient_id": pid,
                "height": 512,
                "width": 512,
                "min_val": 0.0,
                "max_val": 255.0,
                "mean_val": 128.0
            })

    df = pd.DataFrame(records)
    split_df, summary = split_dataset(df, test_size=0.15, val_size=0.15, random_seed=42, save_outputs=False)

    train_patients = set(split_df[split_df["split"] == "train"]["patient_id"])
    val_patients = set(split_df[split_df["split"] == "val"]["patient_id"])
    test_patients = set(split_df[split_df["split"] == "test"]["patient_id"])

    assert len(train_patients.intersection(val_patients)) == 0
    assert len(train_patients.intersection(test_patients)) == 0
    assert len(val_patients.intersection(test_patients)) == 0
    assert (split_df["split"].isin(["train", "val", "test"])).all()

def test_split_reproducibility():
    """Verify that split_dataset produces identical results with the same random seed."""
    records = []
    for pid in [f"P_{i}" for i in range(20)]:
        records.append({
            "file_name": f"{pid}.mat",
            "image_path": f"dummy_{pid}.npy",
            "mask_path": f"dummy_{pid}_mask.npy",
            "label": 1 if int(pid.split('_')[1]) % 2 == 0 else 2,
            "label_name": "meningioma",
            "patient_id": pid,
            "height": 512, "width": 512,
            "min_val": 0, "max_val": 255, "mean_val": 100
        })
    df = pd.DataFrame(records)

    df1, s1 = split_dataset(df.copy(), random_seed=42, save_outputs=False)
    df2, s2 = split_dataset(df.copy(), random_seed=42, save_outputs=False)

    assert (df1["split"] == df2["split"]).all()
    assert s1["splits"]["train_patients"] == s2["splits"]["train_patients"]
