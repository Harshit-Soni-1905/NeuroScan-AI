"""
NeuroScan AI - Grad-CAM Explainability Module

Generates Gradient-weighted Class Activation Maps (Grad-CAM) for the
ResNet50 brain tumor classification model.

Highlights image regions that most influence the model's prediction,
without performing tumor segmentation or claiming clinical diagnosis.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep
Networks without Re-training" (ICLR 2017).
"""

import cv2
import numpy as np
import torch


class GradCAM:
    """
    Grad-CAM implementation for PyTorch models.

    Uses gradients of the target class score w.r.t. the final convolutional
    feature maps to produce a coarse localization map highlighting important
    image regions for the model's prediction.
    """

    def __init__(self, model, target_layer, device=None):
        """
        Initialize GradCAM.

        Args:
            model: PyTorch model (nn.Module).
            target_layer: nn.Module - the target convolutional layer for Grad-CAM.
            device: torch.device - computation device (defaults to model device).
        """
        self.model = model
        self.target_layer = target_layer
        self.device = device or next(model.parameters()).device

        # Hook storage
        self.activation = None
        self.gradient = None
        self._forward_handle = None
        self._backward_handle = None

        # Register forward and backward hooks
        self._forward_handle = self.target_layer.register_forward_hook(
            self._forward_hook
        )
        self._backward_handle = self.target_layer.register_full_backward_hook(
            self._backward_hook
        )

    def _forward_hook(self, module, input, output):
        """Save forward pass activations from the target layer."""
        self.activation = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        """Save gradients of the target layer's output w.r.t. the class score."""
        if isinstance(grad_output, tuple):
            self.gradient = grad_output[0]
        else:
            self.gradient = grad_output

    def remove_hooks(self):
        """Remove both forward and backward hooks safely."""
        if self._forward_handle is not None:
            try:
                self._forward_handle.remove()
            except Exception:
                pass
            self._forward_handle = None
        if self._backward_handle is not None:
            try:
                self._backward_handle.remove()
            except Exception:
                pass
            self._backward_handle = None

    @staticmethod
    def overlay_heatmap_on_image(original_img, heatmap, alpha=0.5,
                                  colormap=cv2.COLORMAP_JET):
        """
        Overlay Grad-CAM heatmap on the original image.

        Correct blending: overlay = (1 - alpha) * original + alpha * heatmap_colored

        Args:
            original_img: np.ndarray of shape (H, W) or (H, W, C) - original image
                in float32 [0, 1] range (already normalized).
            heatmap: np.ndarray of shape (H, W) - Grad-CAM heatmap (0-1 range).
            alpha: float - transparency for the heatmap overlay (0 to 1).
            colormap: int - OpenCV colormap to apply to heatmap.

        Returns:
            np.ndarray of shape (H, W, 3) - overlaid RGB float image in [0, 1] range.
        """
        # Validate alpha range
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"Alpha must be between 0.0 and 1.0, got {alpha}")

        # Ensure heatmap is 2D
        if heatmap.ndim == 3:
            heatmap = heatmap.squeeze()

        # Resize heatmap to match original image dimensions if needed
        if heatmap.shape[:2] != original_img.shape[:2]:
            heatmap = cv2.resize(
                heatmap, (original_img.shape[1], original_img.shape[0])
            )

        # Apply colormap to heatmap
        heatmap_colored = cv2.applyColorMap(
            (heatmap * 255).astype(np.uint8), colormap
        )

        # Convert colored heatmap back to float32 [0, 1]
        heatmap_float = heatmap_colored.astype(np.float32) / 255.0

        # Ensure original image is float32 [0, 1]
        if original_img.dtype != np.float32:
            if original_img.dtype == np.uint8:
                original_img = original_img.astype(np.float32) / 255.0
            else:
                original_img = original_img.astype(np.float32)
            # Clip to [0, 1] just in case
            original_img = np.clip(original_img, 0, 1)

        # Handle different original image formats
        if original_img.ndim == 2:
            # Grayscale original -> expand to 3 channels
            original_img_3ch = np.stack(
                [original_img, original_img, original_img], axis=2
            )
        elif original_img.ndim == 3 and original_img.shape[2] == 1:
            original_img_3ch = np.concatenate(
                [original_img, original_img, original_img], axis=2
            )
        else:
            original_img_3ch = original_img

        # Validate dimensions match
        if heatmap.shape[:2] != original_img_3ch.shape[:2]:
            raise ValueError(
                f"Heatmap spatial dims {heatmap.shape[:2]} don't match original "
                f"image dims {original_img_3ch.shape[:2]} after resize."
            )

        # Correct blending: overlay = (1 - alpha) * original + alpha * heatmap_colored
        overlay = (1.0 - alpha) * original_img_3ch + alpha * heatmap_float
        overlay = np.clip(overlay, 0.0, 1.0)

        return overlay

    def generate_cam(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap for a single input tensor.

        Args:
            input_tensor: torch.Tensor of shape (1, 3, H, W) - batched input.
            target_class: int or None - target class index.
                       If None, uses the model's predicted class.

        Returns:
            np.ndarray of shape (H, W) - Grad-CAM heatmap normalized to [0, 1].
        """
        self.model.eval()

        # Clear previous hook data
        self.activation = None
        self.gradient = None

        # Forward pass with gradients enabled (no torch.no_grad())
        # We need gradients flowing backward from the target class score
        output = self.model(input_tensor)

        # Select target class score if not provided
        if target_class is None:
            target_class = torch.argmax(output, dim=1).item()
        else:
            # Validate target class index
            if target_class < 0 or target_class >= output.shape[1]:
                raise ValueError(
                    f"target_class={target_class} is invalid for output with "
                    f"{output.shape[1]} classes. Must be in range [0, {output.shape[1] - 1}]."
                )

        # Zero gradients
        self.model.zero_grad()

        # Select the score for the target class
        target_score = output[0, target_class]

        # Backward pass - compute gradients of the target score
        target_score.backward(retain_graph=True)

        # Check we have both activations and gradients from the SAME forward pass
        if self.activation is None or self.gradient is None:
            raise RuntimeError(
                "GradCAM failed: activations or gradients not captured. "
                "Ensure the model is in evaluation mode and the target "
                "layer is a convolutional layer."
            )

        # Gradients shape: (batch, channels, height, width)
        # Activations shape: (batch, channels, height, width)
        gradients = self.gradient  # (1, C, H, W)
        activations = self.activation  # (1, C, H, W)

        # Global average pooling of gradients -> channel weights
        # Average over spatial dimensions (H, W), result shape: (1, C)
        weights = gradients.view(gradients.size(1), -1).mean(dim=1).detach()

        # Weighted combination of activations
        # weights: (C,), activations: (1, C, H, W)
        cam = torch.zeros(activations.size(2), activations.size(3),
                          device=self.device)

        for w, a in zip(weights, activations[0]):
            cam += w * a.detach()

        # Apply ReLU to remove negative values
        cam = torch.relu(cam)

        # Resize heatmap to original input spatial dimensions
        # cam shape: (H_cam, W_cam) -> resize to (H, W) original input size
        cam = torch.nn.functional.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=input_tensor.shape[2:],  # (H, W) original input
            mode="bilinear",
            align_corners=False,
        )

        # Normalize to [0, 1] range
        cam_min = cam.min()
        cam_max = cam.max()
        if cam_max - cam_min > 0:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        # Convert to numpy and release GPU references
        cam_np = cam.squeeze().detach().cpu().numpy()

        # Release references to GPU tensors to free VRAM
        self.activation = None
        self.gradient = None

        # Sanity check: ensure no NaN or Inf
        if not np.all(np.isfinite(cam_np)):
            raise RuntimeError(
                f"GradCAM produced non-finite heatmap values. "
                f"This may indicate numerical instability."
            )

        return cam_np