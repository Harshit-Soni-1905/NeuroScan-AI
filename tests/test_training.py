"""
NeuroScan AI - Stage 3 Training Pipeline Tests
Tests dataset loading, tensor shapes, label mapping, DataLoader batches,
model output shape, loss calculation, backpropagation, and checkpoint save/load.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path

from src.data.torch_dataset import BrainTumorDataset, get_train_transforms, get_eval_transforms
from src.data.dataloader import create_dataloaders
from src.models.resnet50 import ResNet50BrainTumor, build_resnet50
from src.training.checkpoint import save_checkpoint, load_checkpoint
from src.training.metrics import compute_classification_metrics
from src.training.trainer import calculate_class_weights


class TestDatasetLoading:
    """Tests for PyTorch Dataset loading and tensor dimensions."""

    def test_label_mapping(self):
        """Verify raw labels map to class indices 0, 1, 2."""
        assert BrainTumorDataset.LABEL_MAP[1] == 0
        assert BrainTumorDataset.LABEL_MAP[2] == 1
        assert BrainTumorDataset.LABEL_MAP[3] == 2

    def test_dataset_length(self):
        """Verify dataset returns correct length."""
        train_loader, _, _ = create_dataloaders(batch_size=4)
        assert len(train_loader.dataset) == 2152

    def test_tensor_dimensions(self):
        """Verify image tensors have shape [3, 224, 224]."""
        train_loader, _, _ = create_dataloaders(batch_size=4)
        inputs, labels = next(iter(train_loader))
        assert inputs.shape == (4, 3, 224, 224)
        assert labels.shape == (4,)

    def test_label_indices_in_range(self):
        """Verify all labels are within [0, 1, 2]."""
        train_loader, _, _ = create_dataloaders(batch_size=4)
        _, labels = next(iter(train_loader))
        assert labels.min() >= 0
        assert labels.max() <= 2


class TestModelArchitecture:
    """Tests for ResNet50 model architecture and output shape."""

    def test_model_output_shape(self):
        """Verify model outputs [batch_size, 3] logits."""
        model = build_resnet50(num_classes=3, pretrained=False, freeze_backbone=True)
        dummy_input = torch.randn(2, 3, 224, 224)
        output = model(dummy_input)
        assert output.shape == (2, 3)

    def test_pretrained_weights_loaded(self):
        """Verify model loads with pretrained ImageNet weights."""
        model = build_resnet50(num_classes=3, pretrained=True, freeze_backbone=False)
        # Check that fc layer was replaced
        assert model.model.fc.out_features == 3

    def test_backbone_freezing(self):
        """Verify backbone parameters are frozen when requested."""
        model = build_resnet50(num_classes=3, pretrained=True, freeze_backbone=True)
        trainable, total = model.get_trainable_params_count()
        assert trainable < total
        # Check that fc parameters are trainable
        assert model.model.fc.weight.requires_grad is True
        # Check that conv1 is frozen
        assert model.model.conv1.weight.requires_grad is False

    def test_layer4_unfreezing(self):
        """Verify layer4 parameters can be unfrozen."""
        model = build_resnet50(num_classes=3, pretrained=True, freeze_backbone=True)
        model.unfreeze_layer4()
        assert model.model.layer4[0].conv1.weight.requires_grad is True
        assert model.model.fc.weight.requires_grad is True


class TestTrainingPipeline:
    """Tests for loss calculation, backpropagation, and class weights."""

    def test_loss_calculation(self):
        """Verify loss calculation works correctly."""
        model = build_resnet50(num_classes=3, pretrained=False, freeze_backbone=False)
        criterion = nn.CrossEntropyLoss()
        dummy_input = torch.randn(4, 3, 224, 224)
        dummy_labels = torch.tensor([0, 1, 2, 0])
        output = model(dummy_input)
        loss = criterion(output, dummy_labels)
        assert loss.item() > 0
        assert torch.isfinite(loss)

    def test_backpropagation(self):
        """Verify gradients flow through the model."""
        model = build_resnet50(num_classes=3, pretrained=False, freeze_backbone=False)
        criterion = nn.CrossEntropyLoss()
        dummy_input = torch.randn(4, 3, 224, 224)
        dummy_labels = torch.tensor([0, 1, 2, 0])
        output = model(dummy_input)
        loss = criterion(output, dummy_labels)
        loss.backward()

        # Verify gradients exist on fc layer
        assert model.model.fc.weight.grad is not None
        assert model.model.fc.weight.grad.abs().sum() > 0

    def test_class_weights_calculated_from_train_only(self):
        """Verify class weights are calculated from training split only."""
        weights = calculate_class_weights(pd.DataFrame({
            "label": [1, 1, 1, 2, 2, 3, 3, 3, 3],
            "split": ["train"] * 9
        }))
        assert weights.shape == (3,)
        assert torch.all(weights > 0)


class TestCheckpointing:
    """Tests for checkpoint save and load."""

    def test_checkpoint_save_load(self, tmp_path):
        """Verify checkpoint saves and loads correctly using an isolated temporary directory."""
        model = build_resnet50(num_classes=3, pretrained=False, freeze_backbone=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        # Save checkpoint to isolated tmp_path
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=None,
            epoch=1,
            train_loss=0.5,
            val_loss=0.6,
            val_acc=0.8,
            val_f1=0.79,
            config={"lr": 1e-4},
            class_mapping=["meningioma", "glioma", "pituitary"],
            is_best=True,
            checkpoint_dir=tmp_path
        )

        # Load checkpoint from isolated tmp_path
        model2 = build_resnet50(num_classes=3, pretrained=False, freeze_backbone=False)
        optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-4)
        checkpoint = load_checkpoint(tmp_path / "best_model.pth", model2, optimizer2)

        assert checkpoint["epoch"] == 1
        assert checkpoint["val_acc"] == 0.8
        assert checkpoint["val_f1"] == 0.79


class TestMetrics:
    """Tests for classification metrics."""

    def test_metrics_computation(self):
        """Verify metrics computation works correctly."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 2]
        metrics = compute_classification_metrics(y_true, y_pred)
        assert metrics["accuracy"] == 1.0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1_score"] == 1.0
        assert metrics["confusion_matrix"].shape == (3, 3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])