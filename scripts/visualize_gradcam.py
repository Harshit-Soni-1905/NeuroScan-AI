"""
NeuroScan AI - Grad-CAM Visualization Script

Visualizes Grad-CAM explanations for the trained ResNet50 model.
Generates prediction-targeted heatmaps and optional true-class comparison
heatmaps when the prediction differs from the actual class.
"""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.data.dataset_loader import load_manifest
from src.data.torch_dataset import get_eval_transforms
from src.explainability.gradcam import GradCAM
from src.models.resnet50 import ResNet50BrainTumor


def main():
    print("=" * 70)
    print("NEUROSCAN AI: GRAD-CAM EXPLAINABILITY VISUALIZATION")
    print("=" * 70)

    # 1. Load the existing best checkpoint
    checkpoint_path = BASE_DIR / "checkpoints" / "best_model.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Reconstruct the exact ResNet50 architecture
    model = ResNet50BrainTumor(num_classes=3, pretrained=False)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch')} (Val F1: {checkpoint.get('val_f1'):.4f})")

    # 2. Select representative validation images (one per class)
    # Strictly use the validation split - never the test set
    manifest_df = load_manifest()
    val_manifest = manifest_df[manifest_df["split"] == "val"].reset_index(drop=True)

    class_names = ["Meningioma", "Glioma", "Pituitary"]
    samples_per_class = {}

    for idx, row in val_manifest.iterrows():
        raw_label = int(row["label"])  # 1, 2, 3
        class_idx = raw_label - 1      # 0, 1, 2
        if class_idx not in samples_per_class:
            samples_per_class[class_idx] = row
        if len(samples_per_class) == 3:
            break

    print(f"Selected {len(samples_per_class)} validation samples (one per class).")

    # 3. Setup Grad-CAM target layer: final residual block of ResNet50 (layer4[-1])
    target_layer = model.model.layer4[-1]
    gradcam = GradCAM(model, target_layer, device=device)

    eval_transform = get_eval_transforms()
    save_dir = BASE_DIR / "reports" / "gradcam"
    save_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 4. Generate Visualizations for each sample
        for class_idx, sample_row in sorted(samples_per_class.items()):
            actual_cname = class_names[class_idx]
            img_path = BASE_DIR / sample_row["image_path"]
            raw_img = np.load(img_path)

            # Min-max normalize to float32 [0.0, 1.0]
            img_min = float(raw_img.min())
            img_max = float(raw_img.max())
            if img_max > img_min:
                img_norm = ((raw_img - img_min) / (img_max - img_min)).astype(np.float32)
            else:
                img_norm = np.zeros_like(raw_img, dtype=np.float32)

            # Convert to 3-channel tensor and apply evaluation transforms
            img_3ch = np.stack([img_norm, img_norm, img_norm], axis=0)
            img_tensor = torch.from_numpy(img_3ch).float().unsqueeze(0).to(device)
            transformed_tensor = eval_transform(img_tensor)

            # Forward pass for prediction
            with torch.no_grad():
                logits = model(transformed_tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                pred_idx = logits.argmax().item()
                pred_cname = class_names[pred_idx]
                pred_conf = probs[pred_idx]

            print(f"\n" + "-" * 60)
            print(f"Sample File:       {sample_row['file_name']}")
            print(f"Actual Class:      {actual_cname} (Index: {class_idx}, Raw Label: {class_idx + 1})")
            print(f"Predicted Class:   {pred_cname} (Index: {pred_idx}, Confidence: {pred_conf*100:.2f}%)")
            print(f"Target for XAI:    Predicted Class ({pred_cname})")
            print(f"Probabilities:     Meningioma={probs[0]:.4f}, Glioma={probs[1]:.4f}, Pituitary={probs[2]:.4f}")

            # 5. Generate Grad-CAM for PREDICTED class (explains model's decision)
            heatmap_pred = gradcam.generate_cam(transformed_tensor, target_class=pred_idx)

            # Save Original Image
            orig_path = save_dir / f"sample_{class_idx + 1}_{actual_cname.lower()}_original.png"
            plt.imsave(orig_path, img_norm, cmap="gray")

            # Save Prediction-targeted Heatmap alone
            heatmap_pred_path = save_dir / f"sample_{class_idx + 1}_{actual_cname.lower()}_heatmap_pred_{pred_cname.lower()}.png"
            plt.imsave(heatmap_pred_path, heatmap_pred, cmap="jet")

            # Save Prediction-targeted Overlay using correct float32 blending
            overlay_pred = GradCAM.overlay_heatmap_on_image(img_norm, heatmap_pred, alpha=0.4, colormap=cv2.COLORMAP_JET)
            overlay_pred_path = save_dir / f"sample_{class_idx + 1}_{actual_cname.lower()}_overlay_pred_{pred_cname.lower()}.png"
            plt.imsave(overlay_pred_path, overlay_pred)
            print(f"  [Saved] Prediction explanation overlay: {overlay_pred_path.name}")

            # 6. If prediction differs from actual class, generate true-class comparison heatmap
            if pred_idx != class_idx:
                print(f"  Note: Prediction differs from actual class. Generating comparison true-class heatmap...")
                heatmap_true = gradcam.generate_cam(transformed_tensor, target_class=class_idx)

                heatmap_true_path = save_dir / f"sample_{class_idx + 1}_{actual_cname.lower()}_heatmap_true_{actual_cname.lower()}.png"
                plt.imsave(heatmap_true_path, heatmap_true, cmap="jet")

                overlay_true = GradCAM.overlay_heatmap_on_image(img_norm, heatmap_true, alpha=0.4, colormap=cv2.COLORMAP_JET)
                overlay_true_path = save_dir / f"sample_{class_idx + 1}_{actual_cname.lower()}_overlay_true_{actual_cname.lower()}.png"
                plt.imsave(overlay_true_path, overlay_true)
                print(f"  [Saved] True-class comparison overlay: {overlay_true_path.name}")

    finally:
        # Guarantee hook cleanup
        gradcam.remove_hooks()
        print("\nGrad-CAM hooks successfully detached.")

    print(f"\n[Success] All Grad-CAM visualizations generated and saved to {save_dir}")


if __name__ == "__main__":
    main()
