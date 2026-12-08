"""
NeuroScan AI - PyTorch Dataset for Brain Tumor Classification
Loads grayscale MRI scans from processed NumPy arrays, converts them to 3-channel tensors,
applies dataset-specific train/validation/test transforms, and maps raw labels to indices 0, 1, 2.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from pathlib import Path

try:
    import torchvision.transforms as transforms
except ImportError:
    transforms = None

BASE_DIR = Path(__file__).resolve().parent.parent.parent

class BrainTumorDataset(Dataset):
    """
    PyTorch Dataset wrapper for brain tumor MRI scans.
    Label mapping:
        1 (meningioma) -> 0
        2 (glioma)      -> 1
        3 (pituitary)   -> 2
    """
    LABEL_MAP = {
        1: 0,
        2: 1,
        3: 2
    }
    LABEL_NAMES = {
        0: "meningioma",
        1: "glioma",
        2: "pituitary"
    }

    def __init__(self, manifest_df=None, split="train", transform=None, manifest_path=None):
        if manifest_df is None:
            if manifest_path is None:
                manifest_path = BASE_DIR / "data" / "processed" / "manifest.csv"
            manifest_df = pd.read_csv(manifest_path)

        # Filter by split assignment
        self.data = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
        self.split = split
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = BASE_DIR / row["image_path"]

        # Load raw grayscale MRI scan
        img = np.load(img_path)

        # Min-max normalize to [0.0, 1.0] range
        img_min = float(img.min())
        img_max = float(img.max())
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = np.zeros_like(img)

        # Convert single-channel grayscale to 3-channel tensor for ResNet50
        img_3ch = np.stack([img, img, img], axis=0)  # Shape: (3, H, W)
        img_tensor = torch.from_numpy(img_3ch).float()

        # Apply geometric and normalization transforms
        if self.transform is not None:
            img_tensor = self.transform(img_tensor)

        # Map raw label to class index 0, 1, 2
        label_idx = self.LABEL_MAP[int(row["label"])]

        return img_tensor, torch.tensor(label_idx, dtype=torch.long)


def get_train_transforms():
    """
    Returns training augmentation transforms.
    - Random horizontal flip (safe for brain MRI due to left/right symmetry)
    - Small random rotation (represents minor head tilt during scanning)
    - Resize to 224x224
    - ImageNet normalization statistics
    """
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=(-8, 8)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def get_eval_transforms():
    """
    Returns validation and test transforms.
    NO AUGMENTATION is applied to validation or test sets to preserve original scan statistics.
    """
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])