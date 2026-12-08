"""
NeuroScan AI - PyTorch DataLoaders
Creates train, validation, and test DataLoaders using our custom BrainTumorDataset.
Optimized for Windows and NVIDIA RTX 3050 4GB VRAM.
"""

import torch
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional

from src.data.torch_dataset import BrainTumorDataset, get_train_transforms, get_eval_transforms
from src.utils.reproducibility import seed_worker

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = BASE_DIR / "data" / "processed" / "manifest.csv"

def create_dataloaders(batch_size=4, num_workers=2, pin_memory=True, seed: Optional[int] = 42):
    """
    Creates training, validation, and test DataLoaders with reproducible seeding controls.
    """
    train_transform = get_train_transforms()
    eval_transform = get_eval_transforms()

    # Initialize datasets
    train_dataset = BrainTumorDataset(
        manifest_path=MANIFEST_PATH, split="train", transform=train_transform
    )
    val_dataset = BrainTumorDataset(
        manifest_path=MANIFEST_PATH, split="val", transform=eval_transform
    )
    test_dataset = BrainTumorDataset(
        manifest_path=MANIFEST_PATH, split="test", transform=eval_transform
    )

    # Initialize reproducible generator and worker init function
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
        worker_fn = seed_worker
    else:
        generator = None
        worker_fn = None

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False,
        generator=generator,
        worker_init_fn=worker_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False,
        worker_init_fn=worker_fn,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False,
        worker_init_fn=worker_fn,
    )

    print("=" * 60)
    print("NeuroScan AI - DataLoader Verification")
    print("=" * 60)
    print(f"Training set size:      {len(train_dataset)} images")
    print(f"Validation set size:    {len(val_dataset)} images")
    print(f"Test set size:          {len(test_dataset)} images")
    print(f"Batch size:             {batch_size}")
    print(f"Workers:                {num_workers}")
    print(f"Pin Memory:             {pin_memory}")
    print("=" * 60)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    create_dataloaders()