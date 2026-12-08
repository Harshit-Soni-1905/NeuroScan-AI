"""
NeuroScan AI - ResNet50 Transfer Learning Model
Loads torchvision ResNet50 pretrained on ImageNet and replaces the final classification head
to output exactly three logits for Meningioma, Glioma, and Pituitary tumor classification.
"""

import torch
import torch.nn as nn
from torchvision import models

class ResNet50BrainTumor(nn.Module):
    """
    Pretrained ResNet50 model adapted for 3-class brain tumor classification.
    Provides configurable freezing of backbone layers for Phase A and Phase B training.
    """

    def __init__(self, num_classes=3, pretrained=True):
        """
        Initializes ResNet50 with ImageNet pretrained weights.
        Args:
            num_classes (int): Number of output classes (3 for our dataset).
            pretrained (bool): Whether to load torchvision ImageNet pretrained weights.
        """
        super(ResNet50BrainTumor, self).__init__()
        self.num_classes = num_classes

        # Load ResNet50 with ImageNet pretrained weights using supported torchvision API
        if pretrained:
            self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        else:
            self.model = models.resnet50(weights=None)

        # Replace the final fully connected classification layer
        # Original ResNet50 fc layer: in_features=2048, out_features=1000 (ImageNet)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def freeze_backbone(self):
        """
        Freezes all layers except the final classification head (fc).
        Useful for Phase A training where only the classifier is trained.
        """
        print("Freezing ResNet50 backbone parameters...")
        for name, param in self.model.named_parameters():
            if not name.startswith("fc"):
                param.requires_grad = False

    def unfreeze_layer4(self):
        """
        Unfreezes layer4 (final residual block) and the classification head.
        Useful for Phase B training where we fine-tune the final convolutional block.
        """
        print("Unfreezing ResNet50 layer4 and fc head...")
        for name, param in self.model.named_parameters():
            if name.startswith("layer4") or name.startswith("fc"):
                param.requires_grad = True

    def unfreeze_all(self):
        """
        Unfreezes all layers of the ResNet50 model for full fine-tuning.
        """
        print("Unfreezing all ResNet50 parameters...")
        for param in self.model.parameters():
            param.requires_grad = True

    def get_trainable_params_count(self):
        """
        Returns the number of trainable and total parameters in the model.
        """
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        return trainable, total

    def forward(self, x):
        """
        Forward pass of the model.
        Args:
            x (torch.Tensor): Input image tensor of shape (B, 3, 224, 224).
        Returns:
            torch.Tensor: Output logits of shape (B, num_classes).
        """
        return self.model(x)

    def print_model_summary(self):
        """
        Prints a summary of the model architecture and parameter counts.
        """
        trainable, total = self.get_trainable_params_count()
        print("=" * 60)
        print("ResNet50 Brain Tumor Classification Model Summary")
        print("=" * 60)
        print(f"Total parameters:       {total:,}")
        print(f"Trainable parameters:  {trainable:,}")
        print(f"Frozen parameters:     {total - trainable:,}")
        print("=" * 60)


def build_resnet50(num_classes=3, pretrained=True, freeze_backbone=True):
    """
    Helper function to build and configure the ResNet50 model.
    Args:
        num_classes (int): Number of output classes.
        pretrained (bool): Whether to use ImageNet pretrained weights.
        freeze_backbone (bool): Whether to freeze backbone layers initially.
    Returns:
        ResNet50BrainTumor: Configured model instance.
    """
    model = ResNet50BrainTumor(num_classes=num_classes, pretrained=pretrained)
    if freeze_backbone:
        model.freeze_backbone()
    model.print_model_summary()
    return model