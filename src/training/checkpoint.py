"""
NeuroScan AI - Checkpoint Manager
Saves and loads model checkpoints, optimizer state, scheduler state, and training configuration.
"""

import json
import torch
from pathlib import Path

from src.utils.reproducibility import get_reproducibility_metadata

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    train_loss,
    val_loss,
    val_acc,
    val_f1,
    config,
    class_mapping,
    is_best=False,
    checkpoint_dir=None
):
    """
    Saves a training checkpoint. If is_best is True, saves as best_model.pth.
    """
    target_dir = Path(checkpoint_dir) if checkpoint_dir is not None else CHECKPOINT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "val_f1": val_f1,
        "config": config,
        "class_mapping": class_mapping,
        "reproducibility_metadata": get_reproducibility_metadata(
            seed=config.get("random_seed", 42) if isinstance(config, dict) else 42,
            deterministic=config.get("deterministic", True) if isinstance(config, dict) else True,
        ),
    }

    # Save latest checkpoint
    latest_path = target_dir / "latest_checkpoint.pth"
    torch.save(checkpoint, latest_path)
    print(f"Latest checkpoint saved to {latest_path}")

    # Save best checkpoint
    if is_best:
        best_path = target_dir / "best_model.pth"
        torch.save(checkpoint, best_path)
        print(f"Best model checkpoint saved to {best_path} (Epoch: {epoch}, Val F1: {val_f1:.4f}, Val Acc: {val_acc:.4f})")
        # Verify immediately
        verify_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        assert verify_ckpt["epoch"] == epoch, f"Verification failed: saved epoch {verify_ckpt['epoch']} != {epoch}"
        assert abs(verify_ckpt["val_f1"] - val_f1) < 1e-5, "Verification failed on val_f1"

    # Save training configuration and class mapping as JSON for reproducibility
    config_to_save = dict(config) if isinstance(config, dict) else {"raw_config": str(config)}
    if "reproducibility_metadata" not in config_to_save:
        config_to_save["reproducibility_metadata"] = checkpoint["reproducibility_metadata"]

    config_path = target_dir / "training_config.json"
    with open(config_path, "w") as f:
        json.dump(config_to_save, f, indent=2)

    class_map_path = target_dir / "class_mapping.json"
    with open(class_map_path, "w") as f:
        json.dump(class_mapping, f, indent=2)


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, device="cpu"):
    """
    Loads a training checkpoint and restores model, optimizer, and scheduler states.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    print(f"Checkpoint loaded from {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch')}")
    print(f"  Train Loss: {checkpoint.get('train_loss'):.4f}")
    print(f"  Val Loss: {checkpoint.get('val_loss'):.4f}")
    print(f"  Val Acc: {checkpoint.get('val_acc'):.4f}")
    print(f"  Val F1: {checkpoint.get('val_f1'):.4f}")

    return checkpoint