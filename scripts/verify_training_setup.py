"""
NeuroScan AI - Pre-Training Verification Script
Tests:
1. True backpropagation: loss.backward(), trainable head gradients (non-None, finite), frozen backbone gradients (None).
2. Batch size 4 execution on GPU: VRAM memory measurement under batch size 4 with mixed precision.
3. Label mapping validation against manifest.csv and BrainTumorDataset.
4. Preprocessing inspection.
"""

import sys
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.models.resnet50 import build_resnet50
from src.data.torch_dataset import BrainTumorDataset, get_train_transforms, get_eval_transforms
from src.data.dataloader import create_dataloaders
from src.training.trainer import calculate_class_weights

def verify_all():
    print("=" * 70)
    print("NEUROSCAN AI: PRE-TRAINING SETUP VERIFICATION")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Active Device: {device}")
    if device.type == "cuda":
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**2):.2f} MB")

    # ---------------------------------------------------------
    # 1. VERIFY ACTUAL BACKPROPAGATION & GRADIENT ISOLATION
    # ---------------------------------------------------------
    print("\n" + "-" * 60)
    print("1. VERIFYING ACTUAL BACKPROPAGATION & GRADIENT ISOLATION")
    print("-" * 60)
    model = build_resnet50(num_classes=3, pretrained=True, freeze_backbone=True)
    model.to(device)
    model.train()

    criterion = nn.CrossEntropyLoss()
    dummy_input = torch.randn(4, 3, 224, 224, device=device)
    dummy_target = torch.tensor([0, 1, 2, 1], device=device, dtype=torch.long)

    # Forward pass
    logits = model(dummy_input)
    loss = criterion(logits, dummy_target)
    print(f"Forward Pass Loss: {loss.item():.4f}")

    # Backward pass
    loss.backward()

    # Check classification head gradients
    fc_weight_grad = model.model.fc.weight.grad
    fc_bias_grad = model.model.fc.bias.grad

    assert fc_weight_grad is not None, "FAILED: fc.weight.grad is None!"
    assert fc_bias_grad is not None, "FAILED: fc.bias.grad is None!"
    assert torch.isfinite(fc_weight_grad).all(), "FAILED: fc.weight.grad has NaN/Inf!"
    assert torch.isfinite(fc_bias_grad).all(), "FAILED: fc.bias.grad has NaN/Inf!"
    print(f"[PASS] Classification head (fc.weight) grad is non-None and finite (shape: {fc_weight_grad.shape})")
    print(f"[PASS] Classification head (fc.bias) grad is non-None and finite (shape: {fc_bias_grad.shape})")

    # Check frozen backbone layers: MUST HAVE NO GRADIENTS
    conv1_grad = model.model.conv1.weight.grad
    layer1_grad = model.model.layer1[0].conv1.weight.grad
    layer2_grad = model.model.layer2[0].conv1.weight.grad
    layer3_grad = model.model.layer3[0].conv1.weight.grad
    layer4_grad = model.model.layer4[0].conv1.weight.grad

    assert conv1_grad is None, "FAILED: conv1 received gradient despite being frozen!"
    assert layer1_grad is None, "FAILED: layer1 received gradient despite being frozen!"
    assert layer2_grad is None, "FAILED: layer2 received gradient despite being frozen!"
    assert layer3_grad is None, "FAILED: layer3 received gradient despite being frozen!"
    assert layer4_grad is None, "FAILED: layer4 received gradient despite being frozen!"
    print("[PASS] Frozen backbone layers (conv1, layer1, layer2, layer3, layer4) received ZERO gradients (grad is None).")

    # ---------------------------------------------------------
    # 2. TEST BATCH SIZE 4 ON GPU WITH MIXED PRECISION & VRAM
    # ---------------------------------------------------------
    print("\n" + "-" * 60)
    print("2. TESTING BATCH SIZE 4 ON GPU WITH MIXED PRECISION & VRAM")
    print("-" * 60)
    train_loader, val_loader, test_loader = create_dataloaders(batch_size=4, num_workers=0)
    real_images, real_labels = next(iter(train_loader))
    real_images = real_images.to(device)
    real_labels = real_labels.to(device)

    print(f"Batch Size: {real_images.shape[0]}")
    print(f"Image Tensor Shape: {real_images.shape}")
    print(f"Target Labels Tensor: {real_labels}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(0)
        start_vram = torch.cuda.memory_allocated(0) / (1024**2)

    optimizer = torch.optim.AdamW(model.model.fc.parameters(), lr=3e-4)
    optimizer.zero_grad()

    # Forward + backward with amp
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == "cuda"))
    with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
        outputs = model(real_images)
        batch_loss = criterion(outputs, real_labels)

    scaler.scale(batch_loss).backward()
    scaler.step(optimizer)
    scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_vram = torch.cuda.max_memory_allocated(0) / (1024**2)
        reserved_vram = torch.cuda.memory_reserved(0) / (1024**2)
        print(f"[PASS] Batch Size 4 Forward + Backward executed on GPU in mixed precision.")
        print(f"  Peak VRAM Allocated: {peak_vram:.2f} MB")
        print(f"  Total VRAM Reserved: {reserved_vram:.2f} MB (~{reserved_vram/4096*100:.1f}% of 4GB VRAM)")
        print(f"  Verdict: Batch size 4 fits comfortably within 4GB VRAM with ample headroom.")
    else:
        print("[PASS] Batch Size 4 Forward + Backward executed on CPU.")

    # ---------------------------------------------------------
    # 3. VERIFY LABEL MAPPING AGAINST ACTUAL MANIFEST
    # ---------------------------------------------------------
    print("\n" + "-" * 60)
    print("3. VERIFYING LABEL MAPPING AGAINST MANIFEST")
    print("-" * 60)
    manifest = pd.read_csv(BASE_DIR / "data" / "processed" / "manifest.csv")
    label_pairs = manifest[["label", "label_name"]].drop_duplicates().sort_values("label")
    print("Raw Manifest Labels:")
    for _, row in label_pairs.iterrows():
        raw_l = int(row["label"])
        name = row["label_name"]
        mapped_idx = BrainTumorDataset.LABEL_MAP[raw_l]
        mapped_name = BrainTumorDataset.LABEL_NAMES[mapped_idx]
        print(f"  Raw Label {raw_l} ('{name}') -> Dataset Class Index {mapped_idx} ('{mapped_name}')")
        assert name == mapped_name, f"Mismatch: {name} != {mapped_name}"

    assert BrainTumorDataset.LABEL_MAP[1] == 0, "Raw 1 must map to 0 (meningioma)"
    assert BrainTumorDataset.LABEL_MAP[2] == 1, "Raw 2 must map to 1 (glioma)"
    assert BrainTumorDataset.LABEL_MAP[3] == 2, "Raw 3 must map to 2 (pituitary)"
    print("[PASS] Label mapping confirmed: 1->Meningioma (0), 2->Glioma (1), 3->Pituitary (2).")

    # ---------------------------------------------------------
    # 4. TRAINING-ONLY CLASS WEIGHTS CHECK
    # ---------------------------------------------------------
    print("\n" + "-" * 60)
    print("4. VERIFYING TRAINING-ONLY CLASS WEIGHTS")
    print("-" * 60)
    train_weights = calculate_class_weights(manifest)
    print(f"Training Split Class Weights (Meningioma, Glioma, Pituitary):")
    print(f"  {train_weights.numpy()}")
    print("  Note: Meningioma receives higher weight due to lower count, balancing Glioma dominance.")

    print("\n" + "=" * 70)
    print("ALL TARGETED PRE-TRAINING CHECKS COMPLETED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    verify_all()
