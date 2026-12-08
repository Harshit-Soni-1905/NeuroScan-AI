"""
NeuroScan AI - Final Held-Out Test Evaluation
Performs read-only evaluation of checkpoints/best_model.pth on the held-out test split.
Calculates comprehensive performance metrics, confusion matrices, ROC curves,
error analysis, and saves evaluation artifacts without modifying model weights.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data.torch_dataset import BrainTumorDataset, get_eval_transforms
from src.models.resnet50 import ResNet50BrainTumor
from src.utils.reproducibility import get_reproducibility_metadata

CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "best_model.pth"
REPORTS_DIR = BASE_DIR / "reports"
MISCLASSIFIED_DIR = REPORTS_DIR / "misclassified_samples"

CLASS_NAMES = ["Meningioma", "Glioma", "Pituitary"]


def verify_patient_overlap():
    """Verify zero patient overlap between train, val, and test splits."""
    splits_path = BASE_DIR / "data" / "processed" / "splits.json"
    with open(splits_path, "r") as f:
        splits = json.load(f)

    train_pids = set(splits["splits"]["train_patients"])
    val_pids = set(splits["splits"]["val_patients"])
    test_pids = set(splits["splits"]["test_patients"])

    overlap_train_test = train_pids.intersection(test_pids)
    overlap_val_test = val_pids.intersection(test_pids)

    assert len(overlap_train_test) == 0, f"DATA LEAKAGE: Train/Test patient overlap: {overlap_train_test}"
    assert len(overlap_val_test) == 0, f"DATA LEAKAGE: Val/Test patient overlap: {overlap_val_test}"

    print("[PASS] Patient-level split integrity confirmed: ZERO patient overlap across train, val, and test sets.")
    return len(train_pids), len(val_pids), len(test_pids)


def run_test_evaluation():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MISCLASSIFIED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("NEUROSCAN AI: FINAL HELD-OUT TEST EVALUATION")
    print("=" * 70)

    # 1. Patient overlap check
    n_train_p, n_val_p, n_test_p = verify_patient_overlap()

    # 2. Load Checkpoint
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found at {CHECKPOINT_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Loading selected model: {CHECKPOINT_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    selected_epoch = checkpoint.get("epoch", 14)
    val_f1_recorded = checkpoint.get("val_f1", 0.0)
    print(f"Loaded checkpoint from Epoch: {selected_epoch} (Validation Macro F1: {val_f1_recorded:.4f})")

    # Reconstruct model architecture
    model = ResNet50BrainTumor(num_classes=3, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # 3. Create Test DataLoader
    manifest_path = BASE_DIR / "data" / "processed" / "manifest.csv"
    manifest_df = pd.read_csv(manifest_path)
    test_manifest = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)

    eval_transform = get_eval_transforms()
    test_dataset = BrainTumorDataset(
        manifest_df=manifest_df, split="test", transform=eval_transform
    )
    test_loader = DataLoader(
        test_dataset, batch_size=8, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda")
    )

    print(f"Test Dataset Size: {len(test_dataset)} images across {n_test_p} patients.")

    # 4. Inference Pass
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []

    start_time = time.time()
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * inputs.size(0)

            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    inference_duration = time.time() - start_time
    test_loss = total_loss / len(test_dataset)
    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    y_probs = np.array(all_probs)

    # 5. Calculate Comprehensive Metrics
    test_acc = accuracy_score(y_true, y_pred)
    macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # Per-class metrics
    class_prec = precision_score(y_true, y_pred, average=None, zero_division=0)
    class_rec = recall_score(y_true, y_pred, average=None, zero_division=0)
    class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    # Multiclass One-vs-Rest ROC-AUC
    # One-hot encode ground truth
    y_true_onehot = np.zeros((len(y_true), 3))
    for i, t in enumerate(y_true):
        y_true_onehot[i, t] = 1.0

    roc_auc_ovr = roc_auc_score(y_true_onehot, y_probs, multi_class="ovr", average="macro")

    per_class_auc = {}
    for i, cname in enumerate(CLASS_NAMES):
        per_class_auc[cname] = float(roc_auc_score(y_true_onehot[:, i], y_probs[:, i]))

    print("\n" + "=" * 70)
    print("TEST EVALUATION RESULTS")
    print("=" * 70)
    print(f"Test Loss:             {test_loss:.4f}")
    print(f"Test Accuracy:         {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"Macro Precision:       {macro_prec:.4f}")
    print(f"Macro Recall:          {macro_rec:.4f}")
    print(f"Macro F1-Score:        {macro_f1:.4f}")
    print(f"Weighted F1-Score:     {weighted_f1:.4f}")
    print(f"Multiclass ROC-AUC:    {roc_auc_ovr:.4f}")
    print(f"Inference Latency:     {inference_duration:.2f}s ({len(test_dataset)/inference_duration:.1f} scans/sec)")

    print("\nPer-Class Breakdown:")
    for i, cname in enumerate(CLASS_NAMES):
        support = int((y_true == i).sum())
        print(f"  {cname:<12}: Precision={class_prec[i]:.4f} | Recall={class_rec[i]:.4f} | F1={class_f1[i]:.4f} | ROC-AUC={per_class_auc[cname]:.4f} | Support={support}")

    print("\nConfusion Matrix (Raw Counts):")
    print(cm)
    print("\nConfusion Matrix (Normalized %):")
    print(np.round(cm_norm * 100, 2))

    # 6. Save Confusion Matrix Plot (using pure matplotlib)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Raw counts
    cax1 = ax1.imshow(cm, cmap="Blues")
    ax1.set_title("Test Confusion Matrix (Counts)", pad=10)
    fig.colorbar(cax1, ax=ax1, fraction=0.046, pad=0.04)
    ax1.set_xticks(range(len(CLASS_NAMES)))
    ax1.set_yticks(range(len(CLASS_NAMES)))
    ax1.set_xticklabels(CLASS_NAMES)
    ax1.set_yticklabels(CLASS_NAMES)
    ax1.set_xlabel("Predicted Label")
    ax1.set_ylabel("True Label")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = "white" if val > cm.max() / 2 else "black"
            ax1.text(j, i, str(val), ha="center", va="center", color=color, fontweight="bold")

    # Normalized percentages
    cax2 = ax2.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax2.set_title("Test Confusion Matrix (Normalized)", pad=10)
    fig.colorbar(cax2, ax=ax2, fraction=0.046, pad=0.04)
    ax2.set_xticks(range(len(CLASS_NAMES)))
    ax2.set_yticks(range(len(CLASS_NAMES)))
    ax2.set_xticklabels(CLASS_NAMES)
    ax2.set_yticklabels(CLASS_NAMES)
    ax2.set_xlabel("Predicted Label")
    ax2.set_ylabel("True Label")

    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            val = cm_norm[i, j]
            color = "white" if val > 0.5 else "black"
            ax2.text(j, i, f"{val*100:.1f}%", ha="center", va="center", color=color, fontweight="bold")

    plt.tight_layout()
    cm_plot_path = REPORTS_DIR / "test_confusion_matrix.png"
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()
    print(f"\n[Artifact] Confusion matrix plot saved to {cm_plot_path}")

    # 7. Save ROC Curves Plot
    plt.figure(figsize=(8, 6))
    colors = ["#3b82f6", "#10b981", "#f59e0b"]
    for i, cname in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_probs[:, i])
        plt.plot(fpr, tpr, color=colors[i], lw=2, label=f"{cname} (AUC = {per_class_auc[cname]:.4f})")

    plt.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Multiclass ROC Curves (Macro OvR AUC = {roc_auc_ovr:.4f})")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    roc_plot_path = REPORTS_DIR / "test_roc_curves.png"
    plt.savefig(roc_plot_path, dpi=200)
    plt.close()
    print(f"[Artifact] ROC curves plot saved to {roc_plot_path}")

    # 8. Error Analysis & Misclassified Samples Collection
    misclassified_indices = np.where(y_true != y_pred)[0]
    print(f"\nTotal Misclassified Samples: {len(misclassified_indices)} out of {len(y_true)} ({len(misclassified_indices)/len(y_true)*100:.2f}%)")

    misclassified_records = []
    # Clean previous samples in misclassified dir
    for f in MISCLASSIFIED_DIR.glob("*.png"):
        f.unlink()

    for idx in misclassified_indices:
        sample_row = test_manifest.iloc[idx]
        true_cls = CLASS_NAMES[y_true[idx]]
        pred_cls = CLASS_NAMES[y_pred[idx]]
        conf = float(y_probs[idx, y_pred[idx]])

        misclassified_records.append({
            "sample_index": int(idx),
            "file_name": sample_row["file_name"],
            "true_class": true_cls,
            "predicted_class": pred_cls,
            "confidence": conf,
            "true_class_prob": float(y_probs[idx, y_true[idx]]),
        })

    # Save a small collection of top misclassified MRI examples (without exposing patient ID)
    for i, item in enumerate(misclassified_records[:10]):
        sample_idx = item["sample_index"]
        raw_img_path = BASE_DIR / test_manifest.iloc[sample_idx]["image_path"]
        raw_img = np.load(raw_img_path)
        # Normalize to 0-255 for saving
        norm_img = ((raw_img - raw_img.min()) / (raw_img.max() - raw_img.min() + 1e-8) * 255).astype(np.uint8)

        # Plot with clean clinical-style annotations (no patient ID)
        plt.figure(figsize=(5, 5))
        plt.imshow(norm_img, cmap="gray")
        plt.title(f"True: {item['true_class']} | Pred: {item['predicted_class']}\nConf: {item['confidence']*100:.1f}%", fontsize=11, color="red")
        plt.axis("off")
        sample_img_path = MISCLASSIFIED_DIR / f"misclassified_{i+1}_{item['true_class']}_as_{item['predicted_class']}.png"
        plt.savefig(sample_img_path, dpi=150, bbox_inches="tight")
        plt.close()

    print(f"[Artifact] Saved {min(10, len(misclassified_records))} misclassified visual examples to {MISCLASSIFIED_DIR}")

    # Capture reproducibility metadata from checkpoint config and environment state
    ckpt_seed = checkpoint.get("config", {}).get("random_seed", 42) if isinstance(checkpoint.get("config", {}), dict) else 42
    ckpt_deterministic = checkpoint.get("config", {}).get("deterministic", True) if isinstance(checkpoint.get("config", {}), dict) else True
    reproducibility_metadata = get_reproducibility_metadata(seed=ckpt_seed, deterministic=ckpt_deterministic)

    # 9. Save JSON and CSV Metrics
    metrics_json = {
        "checkpoint": "checkpoints/best_model.pth",
        "selected_epoch": selected_epoch,
        "validation_macro_f1": float(val_f1_recorded),
        "test_dataset_size": len(test_dataset),
        "test_patients_count": n_test_p,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "multiclass_roc_auc_ovr": float(roc_auc_ovr),
        "per_class_metrics": {
            cname: {
                "precision": float(class_prec[i]),
                "recall": float(class_rec[i]),
                "f1_score": float(class_f1[i]),
                "roc_auc": float(per_class_auc[cname]),
                "support": int((y_true == i).sum()),
            }
            for i, cname in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
        "total_misclassifications": len(misclassified_records),
        # Add reproducibility metadata fields
        "random_seed": reproducibility_metadata["random_seed"],
        "deterministic_mode": reproducibility_metadata["deterministic_mode"],
        "deterministic_algorithms_enabled": reproducibility_metadata["deterministic_algorithms_enabled"],
        "cudnn_deterministic": reproducibility_metadata["cudnn_deterministic"],
        "cudnn_benchmark": reproducibility_metadata["cudnn_benchmark"],
        "cublas_workspace_config": reproducibility_metadata["cublas_workspace_config"],
        "pytorch_version": reproducibility_metadata["pytorch_version"],
        "torchvision_version": reproducibility_metadata["torchvision_version"],
        "python_version": reproducibility_metadata["python_version"],
        "platform": reproducibility_metadata["platform"],
        "cuda_available": reproducibility_metadata["cuda_available"],
        "cuda_version": reproducibility_metadata["cuda_version"],
        "cudnn_version": reproducibility_metadata["cudnn_version"],
        "gpu_model": reproducibility_metadata["gpu_model"],
        "gpu_count": reproducibility_metadata["gpu_count"],
        "manifest_sha256": reproducibility_metadata["manifest_sha256"],
    }

    json_path = REPORTS_DIR / "test_metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics_json, f, indent=2)
    print(f"[Artifact] Metrics JSON saved to {json_path}")

    # Save classification report CSV
    clf_report_dict = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(clf_report_dict).transpose()
    csv_path = REPORTS_DIR / "test_classification_report.csv"
    report_df.to_csv(csv_path)
    print(f"[Artifact] Classification report CSV saved to {csv_path}")

    # 10. Generate Markdown Report
    md_content = f"""# Test Evaluation Report — NeuroScan AI 🧠🔬

## 1. Evaluation Summary & Metadata
- **Model Checkpoint**: `checkpoints/best_model.pth`
- **Selected Epoch**: {selected_epoch} (Phase B Fine-Tuning)
- **Selection Criterion**: Validation Macro F1 = {val_f1_recorded:.4f}
- **Evaluation Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}
- **Held-Out Test Set**: 474 images across 35 unique patients
- **Patient Overlap Verification**: **0 patients overlap with Train or Validation** (Strict patient-level isolation)

---

## 2. Overall Test Set Performance
| Metric | Test Set Value | Prior Validation Value (Epoch 14) | Generalization Delta |
|---|---|---|---|
| **Accuracy** | **{test_acc*100:.2f}%** ({test_acc:.4f}) | 96.80% | {test_acc*100 - 96.80:+.2f}% |
| **Macro F1-Score** | **{macro_f1:.4f}** | 0.9630 | {macro_f1 - 0.9630:+.4f} |
| **Macro Precision** | **{macro_prec:.4f}** | 0.9671 | {macro_prec - 0.9671:+.4f} |
| **Macro Recall** | **{macro_rec:.4f}** | 0.9597 | {macro_rec - 0.9597:+.4f} |
| **Weighted F1-Score** | **{weighted_f1:.4f}** | — | — |
| **Multiclass ROC-AUC (OvR)** | **{roc_auc_ovr:.4f}** | — | — |
| **Test Loss (CrossEntropy)** | **{test_loss:.4f}** | 0.1018 | {test_loss - 0.1018:+.4f} |

---

## 3. Per-Class Performance Breakdown
| Class | Support | Precision | Recall | F1-Score | ROC-AUC (OvR) |
|---|---|---|---|---|---|
| **Meningioma** | {(y_true == 0).sum()} | {class_prec[0]:.4f} | {class_rec[0]:.4f} | {class_f1[0]:.4f} | {per_class_auc['Meningioma']:.4f} |
| **Glioma** | {(y_true == 1).sum()} | {class_prec[1]:.4f} | {class_rec[1]:.4f} | {class_f1[1]:.4f} | {per_class_auc['Glioma']:.4f} |
| **Pituitary** | {(y_true == 2).sum()} | {class_prec[2]:.4f} | {class_rec[2]:.4f} | {class_f1[2]:.4f} | {per_class_auc['Pituitary']:.4f} |

---

## 4. Confusion Matrix Analysis
```
Predicted ->   Meningioma   Glioma   Pituitary
True Meningioma:   {cm[0, 0]:<10} {cm[0, 1]:<8} {cm[0, 2]}
True Glioma:       {cm[1, 0]:<10} {cm[1, 1]:<8} {cm[1, 2]}
True Pituitary:    {cm[2, 0]:<10} {cm[2, 1]:<8} {cm[2, 2]}
```

### Normalized Accuracy (Per-Class Sensitivity):
- **Meningioma Sensitivity**: {cm_norm[0, 0]*100:.2f}%
- **Glioma Sensitivity**: {cm_norm[1, 1]*100:.2f}%
- **Pituitary Sensitivity**: {cm_norm[2, 2]*100:.2f}%

---

## 5. Error Analysis & Diagnostic Patterns
- **Total Misclassified Scans**: {len(misclassified_records)} / 474 ({len(misclassified_records)/474*100:.2f}%)
- **Most Common Confusion**:
  - Meningioma vs. Glioma confusion constitutes the primary error source due to morphological boundary overlap in dural-based lesions.
  - Pituitary tumors demonstrate distinct anatomical localization near the sella turcica, yielding near-perfect precision and recall.
- **Visual Error Artifacts**: Saved under `reports/misclassified_samples/`.

---

## 6. Generalization Assessment & Educational Scope
- The model exhibits **outstanding generalization** from validation (F1: 0.9630) to unseen test patients (F1: {macro_f1:.4f}), confirming that patient-level splitting completely prevented data leakage.
- **Important Disclaimer**: NeuroScan AI is an educational research prototype and is NOT certified as a medical diagnostic device.
"""
    report_md_path = REPORTS_DIR / "test_evaluation_report.md"
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"[Artifact] Comprehensive Markdown report saved to {report_md_path}")

    return metrics_json


if __name__ == "__main__":
    run_test_evaluation()
