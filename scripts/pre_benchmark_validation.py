"""
NeuroScan AI - Pre-Benchmark Checkpoint Validation
Performs strict pre-benchmark validation of checkpoints/best_model.pth.
"""

import json
from pathlib import Path
import sys
import torch

PROJECT_ROOT = Path("C:/MyWork/Projects/NeuroScan")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def pre_benchmark_validation():
    ckpt_path = PROJECT_ROOT / "checkpoints" / "best_model.pth"
    assert ckpt_path.exists(), f"CRITICAL: Checkpoint {ckpt_path} does not exist!"

    stat = ckpt_path.stat()
    print("=" * 70)
    print("PRE-BENCHMARK CHECKPOINT VALIDATION")
    print("=" * 70)
    print(f"Checkpoint Path:     {ckpt_path.resolve()}")
    print(f"File Size (Bytes):   {stat.st_size}")
    print(f"File Size (MB):      {stat.st_size / (1024 * 1024):.2f} MB")
    print(f"Modification Time:   {stat.st_mtime}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    epoch = ckpt.get("epoch")
    val_f1 = ckpt.get("val_f1")
    val_loss = ckpt.get("val_loss")
    val_acc = ckpt.get("val_acc")

    print(f"Checkpoint Epoch:    {epoch}")
    print(f"Validation F1:       {val_f1}")
    print(f"Validation Loss:     {val_loss}")
    print(f"Validation Accuracy: {val_acc}")

    # Strict requirement 1: epoch == 14
    if epoch != 14:
        raise ValueError(f"CRITICAL FAILURE: Expected epoch 14, found epoch {epoch}. STOPPING.")

    # Strict requirement 2: val_f1 ~= 0.963046
    if abs(val_f1 - 0.963046) >= 1e-4:
        raise ValueError(f"CRITICAL FAILURE: val_f1 {val_f1} is not approximately 0.963046. STOPPING.")

    # Strict requirement 3: val_loss ~= 0.101845
    if abs(val_loss - 0.101845) >= 1e-4:
        raise ValueError(f"CRITICAL FAILURE: val_loss {val_loss} is not approximately 0.101845. STOPPING.")

    # Strict requirement 4: model architecture and class mapping
    state_dict = ckpt.get("model_state_dict", {})
    if "model.fc.weight" not in state_dict or "model.fc.bias" not in state_dict:
        raise ValueError("CRITICAL FAILURE: fc weights not found in model_state_dict. STOPPING.")

    fc_weight = state_dict["model.fc.weight"]
    fc_bias = state_dict["model.fc.bias"]
    print(f"FC Weight Shape:     {tuple(fc_weight.shape)}")
    print(f"FC Bias Shape:       {tuple(fc_bias.shape)}")

    if tuple(fc_weight.shape) != (3, 2048):
        raise ValueError(f"CRITICAL FAILURE: FC weight shape {fc_weight.shape} != (3, 2048). STOPPING.")
    if tuple(fc_bias.shape) != (3,):
        raise ValueError(f"CRITICAL FAILURE: FC bias shape {fc_bias.shape} != (3,). STOPPING.")

    class_mapping = ckpt.get("class_mapping")
    print(f"Class Mapping (ckpt): {class_mapping}")

    # Check class_mapping.json if present
    class_map_file = PROJECT_ROOT / "checkpoints" / "class_mapping.json"
    if class_map_file.exists():
        with open(class_map_file, "r") as f:
            file_map = json.load(f)
        print(f"Class Mapping (file): {file_map}")

    print("=" * 70)
    print("ALL PRE-BENCHMARK VALIDATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 70)
    return {
        "path": str(ckpt_path),
        "size_bytes": stat.st_size,
        "mtime": stat.st_mtime,
        "epoch": epoch,
        "val_f1": val_f1,
        "val_loss": val_loss,
        "val_acc": val_acc,
    }

if __name__ == "__main__":
    pre_benchmark_validation()
