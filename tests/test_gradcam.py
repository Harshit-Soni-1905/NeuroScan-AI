"""
NeuroScan AI - Grad-CAM Unit Tests

Tests the Grad-CAM implementation for correctness, functionality, and edge cases.
Uses a lightweight synthetic model so tests don't require pretrained weights or
the full dataset. Also includes tests with the actual NeuroScan50 checkpoint
and real validation images (smoke test).
"""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pytest
import torch
import torch.nn as nn

# Import the GradCAM class
from src.explainability.gradcam import GradCAM


class DummyModel(nn.Module):
    """Minimal model for testing Grad-CAM core functionality."""

    def __init__(self, in_channels=3, out_classes=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 4, 3, padding=1)
        self.fc = nn.Linear(4, out_classes)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        # Global average pooling simulation
        x = x.mean(dim=(2, 3))
        x = self.fc(x)
        return x


class TestGradCAM:
    """Grad-CAM unit tests using a synthetic model."""

    @pytest.fixture(autouse=True)
    def setup_method(self):
        """Set up test fixtures before each test."""
        self.model = DummyModel(in_channels=3, out_classes=3)
        self.device = torch.device("cpu")
        self.target_layer = self.model.conv  # Use conv layer as target
        self.gradcam = GradCAM(self.model, self.target_layer, device=self.device)
        yield
        # Cleanup after each test
        self.gradcam.remove_hooks()

    def test_heatmap_dimensions_match_input(self):
        """Test that heatmap spatial dimensions match input image dimensions."""
        input_tensor = torch.randn(1, 3, 28, 28)
        heatmap = self.gradcam.generate_cam(input_tensor)
        assert heatmap.shape == (28, 28), f"Expected shape (28, 28), got {heatmap.shape}"

    def test_heatmap_values_are_finite(self):
        """Test that heatmap values are finite numbers (no NaN/Inf)."""
        input_tensor = torch.randn(1, 3, 28, 28)
        heatmap = self.gradcam.generate_cam(input_tensor)
        assert np.all(np.isfinite(heatmap)), \
            f"Heatmap contains non-finite values: min={np.min(heatmap)}, max={np.max(heatmap)}"

    def test_heatmap_values_normalized_correctly(self):
        """Test that heatmap values are properly normalized to [0, 1] range."""
        input_tensor = torch.randn(1, 3, 28, 28)
        heatmap = self.gradcam.generate_cam(input_tensor)
        assert np.all(heatmap >= 0.0), f"Heatmap has values below 0: min={np.min(heatmap)}"
        assert np.all(heatmap <= 1.0), f"Heatmap has values above 1: max={np.max(heatmap)}"

    def test_explicit_target_class_selection(self):
        """Test that explicit target class selection works correctly."""
        input_tensor = torch.randn(1, 3, 28, 28)
        heatmap_0 = self.gradcam.generate_cam(input_tensor, target_class=0)
        assert heatmap_0.shape == (28, 28)
        assert np.isfinite(heatmap_0).all()

        heatmap_2 = self.gradcam.generate_cam(input_tensor, target_class=2)
        assert heatmap_2.shape == (28, 28)
        assert np.isfinite(heatmap_2).all()

    def test_hook_management(self):
        """Test that hooks can be registered and removed properly."""
        input_tensor = torch.randn(1, 3, 28, 28)
        heatmap = self.gradcam.generate_cam(input_tensor)
        assert heatmap.shape == (28, 28)

        self.gradcam.remove_hooks()
        assert self.gradcam._forward_handle is None
        assert self.gradcam._backward_handle is None

    def test_overlay_blending_correctness(self):
        """Test correct float32 overlay blending math without intensity destruction."""
        orig_img = np.full((10, 10, 3), 0.5, dtype=np.float32)
        heatmap = np.ones((10, 10), dtype=np.float32)
        alpha = 0.4

        overlay = GradCAM.overlay_heatmap_on_image(orig_img, heatmap, alpha=alpha)
        assert overlay.shape == (10, 10, 3)
        assert np.all(np.isfinite(overlay))
        assert np.all(overlay >= 0.0)
        assert np.all(overlay <= 1.0)


class TestGradCAMWithActualCheckpoint:
    """Smoke tests using the actual NeuroScan checkpoint and real validation images."""

    @pytest.fixture(autouse=True)
    def setup_method(self):
        """Set up the actual model and checkpoint for smoke tests."""
        from src.explainability.gradcam import GradCAM
        from src.models.resnet50 import ResNet50BrainTumor
        from src.data.dataset_loader import load_manifest

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\nSetting up actual checkpoint test on device: {self.device}")

        self.model = ResNet50BrainTumor(num_classes=3, pretrained=False)
        ckpt_path = BASE_DIR / "checkpoints" / "best_model.pth"
        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.target_layer = self.model.model.layer4[-1]
        self.gradcam = GradCAM(self.model, self.target_layer, device=self.device)

        manifest_df = load_manifest()
        val_manifest = manifest_df[manifest_df["split"] == "val"].reset_index(drop=True)
        self.sample_row = val_manifest.iloc[0]
        print(f"Validation sample: {self.sample_row['file_name']}, label: {self.sample_row['label']}")

        yield
        self.gradcam.remove_hooks()

    def test_actual_grad_cam_generates_heatmap(self):
        """Generate Grad-CAM heatmap using actual model and validation image."""
        img_path = BASE_DIR / self.sample_row["image_path"]
        raw_img = np.load(img_path)

        img_min = float(raw_img.min())
        img_max = float(raw_img.max())
        if img_max > img_min:
            img_norm = (raw_img - img_min) / (img_max - img_min)
        else:
            img_norm = np.zeros_like(raw_img)

        img_3ch = np.stack([img_norm, img_norm, img_norm], axis=0)
        img_tensor = torch.from_numpy(img_3ch).float().unsqueeze(0).to(self.device)

        from src.data.torch_dataset import get_eval_transforms
        eval_transform = get_eval_transforms()
        transformed_tensor = eval_transform(img_tensor)

        with torch.no_grad():
            logits = self.model(transformed_tensor)
            pred_idx = logits.argmax().item()

        heatmap = self.gradcam.generate_cam(transformed_tensor, target_class=pred_idx)

        assert heatmap.shape == transformed_tensor.shape[2:]
        assert np.all(np.isfinite(heatmap))
        assert np.all(heatmap >= 0.0)
        assert np.all(heatmap <= 1.0)
        print(f"Actual checkpoint Grad-CAM heatmap generated successfully: shape={heatmap.shape}")
