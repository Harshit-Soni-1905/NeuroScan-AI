"""
NeuroScan AI - Training Pipeline
Implements the complete training loop with frozen-backbone Phase A and optional layer4 fine-tuning Phase B.
Integrates the existing ResNet50 model, DataLoaders, CrossEntropyLoss, AdamW optimizer,
learning rate scheduler, metrics tracking, GPU memory monitoring, and checkpoint management.
"""

import time
import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from src.models.resnet50 import ResNet50BrainTumor, build_resnet50
from src.data.dataloader import create_dataloaders
from src.training.checkpoint import save_checkpoint, load_checkpoint
from src.training.metrics import MetricsTracker, compute_classification_metrics, print_classification_report

BASE_DIR = Path(__file__).resolve().parent.parent.parent
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def calculate_class_weights(manifest_df):
    """
    Calculate class weights from the training split only for imbalanced dataset handling.
    Returns a weight tensor for use with CrossEntropyLoss.
    """
    train_df = manifest_df[manifest_df["split"] == "train"]
    if len(train_df) == 0:
        return torch.tensor([1.0, 1.0, 1.0])

    # Ensure labels 1, 2, 3 correspond to class indices 0, 1, 2
    label_counts = train_df["label"].value_counts().sort_index()
    total = len(train_df)
    # Inverse frequency weighting
    weights = total / (len(label_counts) * label_counts)
    # Normalize weights so mean weight is 1.0
    weights = weights / weights.sum() * len(label_counts)
    return torch.tensor(weights.values, dtype=torch.float32)


def run_training_phase_a(model, train_loader, val_loader, config, metrics=None):
    """
    Phase A: Freeze the ResNet50 backbone and train only the classification head.
    - Uses AdamW optimizer with a configurable learning rate.
    - Uses CrossEntropyLoss (with class weights from training split only).
    - Tracks training and validation loss, accuracy, precision, recall, F1-score.
    - Saves checkpoint after each epoch.
    - Returns the trained model, metrics history, and best_val_f1.
    """
    print("\n" + "=" * 70)
    print("PHASE A: Training with Frozen ResNet50 Backbone (10 Epochs, LR: 3e-4)")
    print("=" * 70)

    # Freeze the backbone, only train the classification head
    model.freeze_backbone()
    trainable, total = model.get_trainable_params_count()
    print(f"Trainable parameters: {trainable:,} / {total:,}")

    device = config["device"]

    # Use class weights calculated only from training split to handle imbalance
    class_weights = calculate_class_weights(train_loader.dataset.data) if config.get("use_class_weights", True) else torch.tensor([1.0, 1.0, 1.0])
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["learning_rate"],
        weight_decay=config.get("weight_decay", 1e-4)
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config.get("lr_step_size", 10),
        gamma=config.get("lr_gamma", 0.1)
    )

    scaler = torch.amp.GradScaler('cuda', enabled=(config.get("mixed_precision", True) and device == "cuda"))

    num_epochs = config["num_epochs"]
    best_val_f1 = 0.0
    best_epoch = 1
    if metrics is None:
        metrics = MetricsTracker()

    for epoch in range(1, num_epochs + 1):
        start_time = time.time()
        current_lr = optimizer.param_groups[0]['lr']

        # ---- Training Phase ----
        model.train()
        running_loss = 0.0
        all_preds, all_labels = [], []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:2d}/{num_epochs} [Train]", leave=False)
        for inputs, labels in pbar:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device, enabled=(config.get("mixed_precision", True) and device == "cuda")):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * inputs.size(0)
            all_preds.extend(torch.argmax(outputs, dim=1).detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())

        train_loss = running_loss / len(train_loader.dataset)
        train_metrics = compute_classification_metrics(all_labels, all_preds)
        train_acc = train_metrics["accuracy"]
        train_f1 = train_metrics["f1_score"]

        # ---- Validation Phase ----
        model.eval()
        running_val_loss = 0.0
        all_val_preds, all_val_labels = [], []

        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch:2d}/{num_epochs} [Val]", leave=False)
            for inputs, labels in pbar_val:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device, enabled=(config.get("mixed_precision", True) and device == "cuda")):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                running_val_loss += loss.item() * inputs.size(0)
                all_val_preds.extend(torch.argmax(outputs, dim=1).detach().cpu().numpy())
                all_val_labels.extend(labels.detach().cpu().numpy())

        val_loss = running_val_loss / len(val_loader.dataset)
        val_metrics = compute_classification_metrics(all_val_labels, all_val_preds)
        val_acc = val_metrics["accuracy"]
        val_f1 = val_metrics["f1_score"]
        val_precision = val_metrics["precision"]
        val_recall = val_metrics["recall"]

        metrics.update(epoch, train_loss, val_loss, train_acc, val_acc, val_precision, val_recall, val_f1)

        epoch_duration = time.time() - start_time
        print(f"Epoch {epoch:2d}/{num_epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} F1: {train_f1:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} | LR: {current_lr:.1e} | Time: {epoch_duration:.1f}s")

        if device == "cuda":
            vram_mb = torch.cuda.memory_allocated(0) / (1024**2)
            print(f"         GPU Memory Allocated: {vram_mb:.1f} MB")

        # Save checkpoint (best model based on validation F1)
        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            val_acc=val_acc,
            val_f1=val_f1,
            config=config,
            class_mapping=["meningioma", "glioma", "pituitary"],
            is_best=is_best
        )

        scheduler.step()

    print(f"\nPhase A Complete. Best Val F1: {best_val_f1:.4f} (Epoch {best_epoch})")
    return model, metrics, best_val_f1, best_epoch


def run_training_phase_b(model, train_loader, val_loader, config, metrics, best_val_f1=0.0, start_epoch=11):
    """
    Phase B: Unfreeze layer4 and fine-tune with a lower learning rate.
    - Unfreezes layer4 parameters while keeping earlier backbone layers frozen.
    - Uses a lower learning rate (1e-4) for stable fine-tuning.
    - Metrics tracked continuously with Phase A.
    """
    print("\n" + "=" * 70)
    print(f"PHASE B: Fine-tuning layer4 (5 Epochs, LR: {config.get('phase_b_lr', 1e-4):.1e})")
    print("=" * 70)

    model.unfreeze_layer4()
    trainable, total = model.get_trainable_params_count()
    print(f"Trainable parameters after unfreezing layer4: {trainable:,} / {total:,}")

    device = config["device"]
    lr_phase_b = config.get("phase_b_lr", 1e-4)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr_phase_b,
        weight_decay=config.get("weight_decay", 1e-4)
    )

    criterion = nn.CrossEntropyLoss(
        weight=calculate_class_weights(train_loader.dataset.data).to(device)
        if config.get("use_class_weights", True) else torch.tensor([1.0, 1.0, 1.0]).to(device)
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config.get("phase_b_lr_step_size", 5),
        gamma=config.get("lr_gamma", 0.1)
    )

    scaler = torch.amp.GradScaler('cuda', enabled=(config.get("mixed_precision", True) and device == "cuda"))
    num_epochs = config.get("phase_b_epochs", 5)
    best_epoch = None

    for idx in range(num_epochs):
        epoch = start_epoch + idx
        start_time = time.time()
        current_lr = optimizer.param_groups[0]['lr']

        # ---- Training Phase ----
        model.train()
        running_loss = 0.0
        all_preds, all_labels = [], []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:2d}/{start_epoch + num_epochs - 1} [Train]", leave=False)
        for inputs, labels in pbar:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device, enabled=(config.get("mixed_precision", True) and device == "cuda")):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * inputs.size(0)
            all_preds.extend(torch.argmax(outputs, dim=1).detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())

        train_loss = running_loss / len(train_loader.dataset)
        train_metrics = compute_classification_metrics(all_labels, all_preds)
        train_acc = train_metrics["accuracy"]
        train_f1 = train_metrics["f1_score"]

        # ---- Validation Phase ----
        model.eval()
        running_val_loss = 0.0
        all_val_preds, all_val_labels = [], []

        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch:2d}/{start_epoch + num_epochs - 1} [Val]", leave=False)
            for inputs, labels in pbar_val:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device, enabled=(config.get("mixed_precision", True) and device == "cuda")):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                running_val_loss += loss.item() * inputs.size(0)
                all_val_preds.extend(torch.argmax(outputs, dim=1).detach().cpu().numpy())
                all_val_labels.extend(labels.detach().cpu().numpy())

        val_loss = running_val_loss / len(val_loader.dataset)
        val_metrics = compute_classification_metrics(all_val_labels, all_val_preds)
        val_acc = val_metrics["accuracy"]
        val_f1 = val_metrics["f1_score"]
        val_precision = val_metrics["precision"]
        val_recall = val_metrics["recall"]

        metrics.update(epoch, train_loss, val_loss, train_acc, val_acc, val_precision, val_recall, val_f1)

        epoch_duration = time.time() - start_time
        print(f"Epoch {epoch:2d}/{start_epoch + num_epochs - 1} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} F1: {train_f1:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} | LR: {current_lr:.1e} | Time: {epoch_duration:.1f}s")

        if device == "cuda":
            vram_mb = torch.cuda.memory_allocated(0) / (1024**2)
            print(f"         GPU Memory Allocated: {vram_mb:.1f} MB")

        # Save checkpoint if better than best overall F1
        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            val_acc=val_acc,
            val_f1=val_f1,
            config=config,
            class_mapping=["meningioma", "glioma", "pituitary"],
            is_best=is_best
        )

        scheduler.step()

    print(f"\nPhase B Complete. Best Overall Val F1: {best_val_f1:.4f}")
    return model, metrics, best_val_f1


def run_complete_training_pipeline(config=None):
    """
    Runs the complete two-phase training pipeline:
    1. Phase A: 10 epochs with frozen backbone (LR: 3e-4)
    2. Phase B: 5 epochs fine-tuning layer4 (LR: 1e-4)
    Saves checkpoints, training history CSV, and loss/accuracy curve plots.
    """
    total_start_time = time.time()

    default_config = {
        "num_epochs": 10,
        "phase_b_epochs": 5,
        "learning_rate": 3e-4,
        "phase_b_lr": 1e-4,
        "weight_decay": 1e-4,
        "batch_size": 4,
        "use_class_weights": True,
        "mixed_precision": True,
        "lr_step_size": 10,
        "lr_gamma": 0.1,
        "run_phase_b": True,
        "random_seed": 42,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    if config:
        default_config.update(config)

    config = default_config
    device = config["device"]

    # Set random seed for reproducibility
    torch.manual_seed(config["random_seed"])
    if device == "cuda":
        torch.cuda.manual_seed_all(config["random_seed"])

    print("=" * 70)
    print("NEUROSCAN AI: RESNET50 TWO-PHASE TRAINING PIPELINE")
    print("=" * 70)
    print(f"Device:                 {device}")
    if device == "cuda":
        print(f"GPU:                    {torch.cuda.get_device_name(0)}")
        print(f"Total VRAM:             {torch.cuda.get_device_properties(0).total_memory / (1024**2):.1f} MB")
    print(f"Batch Size:             {config['batch_size']}")
    print(f"Phase A Epochs:         {config['num_epochs']} (LR: {config['learning_rate']:.1e})")
    print(f"Phase B Epochs:         {config['phase_b_epochs']} (LR: {config['phase_b_lr']:.1e})")
    print(f"Mixed Precision:        {config['mixed_precision']}")
    print(f"Class Weights:          {config['use_class_weights']} (computed strictly from train split)")
    print("=" * 70)

    # 1. Create DataLoaders
    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=config["batch_size"],
        num_workers=2,
        pin_memory=(device == "cuda")
    )

    # 2. Build ResNet50 model (start with frozen backbone)
    model = build_resnet50(
        num_classes=3,
        pretrained=True,
        freeze_backbone=True
    )
    model = model.to(device)

    # 3. Phase A Training
    model, metrics, best_f1_a, best_ep_a = run_training_phase_a(
        model, train_loader, val_loader, config
    )

    # 4. Phase B Training (layer4 fine-tuning)
    if config.get("run_phase_b", True):
        model, metrics, best_f1_total = run_training_phase_b(
            model, train_loader, val_loader, config,
            metrics=metrics,
            best_val_f1=best_f1_a,
            start_epoch=config["num_epochs"] + 1
        )
    else:
        best_f1_total = best_f1_a

    # 5. Save History & Generate Plots
    history_path = REPORTS_DIR / "training_history.csv"
    metrics.save_history(history_path)
    metrics.plot_curves()

    total_duration = time.time() - total_start_time
    mins, secs = divmod(total_duration, 60)

    print("\n" + "=" * 70)
    print("TRAINING PIPELINE COMPLETE!")
    print("=" * 70)
    print(f"Total Duration:          {int(mins)}m {int(secs)}s")
    print(f"Total Epochs Trained:    {len(metrics.history['epoch'])}")
    print(f"Best Validation F1:      {best_f1_total:.4f}")
    print(f"Checkpoints Saved:       checkpoints/best_model.pth, checkpoints/latest_checkpoint.pth")
    print(f"Training History CSV:    {history_path}")
    print(f"Loss/Acc Curves Plots:   docs/images/training_validation_loss_curves.png")
    print(f"                         docs/images/training_validation_accuracy_curves.png")
    print("=" * 70)

    return model, metrics


if __name__ == "__main__":
    from src.data.dataset_loader import load_manifest
    manifest_df = load_manifest()
    print(f"Manifest loaded: {len(manifest_df)} samples")
    model = build_resnet50(freeze_backbone=True)
    model.eval()
    train_loader, _, _ = create_dataloaders(batch_size=4)
    with torch.no_grad():
        for inputs, labels in train_loader:
            outputs = model(inputs)
            print(f"Smoke test forward pass output shape: {outputs.shape}")
            break
    print("Smoke test passed.")
