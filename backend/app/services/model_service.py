"""
NeuroScan AI - Model Service
Thread-safe singleton model management for ResNet50 inference and Grad-CAM explainability.
"""

import base64
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

# Ensure repository root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import settings
from src.explainability.gradcam import GradCAM
from src.models.resnet50 import ResNet50BrainTumor

logger = logging.getLogger(__name__)


class ModelService:
    """
    Singleton service managing the PyTorch ResNet50 model and Grad-CAM generator.
    Guarantees thread-safe inference and explainability hook isolation via threading.Lock.
    """

    _instance: Optional["ModelService"] = None
    _init_lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "ModelService":
        with cls._init_lock:
            if cls._instance is None:
                cls._instance = super(ModelService, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self.model: Optional[ResNet50BrainTumor] = None
        self.gradcam: Optional[GradCAM] = None
        self.device: torch.device = torch.device(settings.DEVICE)
        self.is_loaded: bool = False
        self.checkpoint_metadata: Dict[str, any] = {}
        self.class_names = settings.CLASS_NAMES
        self.model_name = settings.MODEL_NAME

        # Re-entrant lock for thread-safe inference and Grad-CAM hook execution
        self._inference_lock = threading.Lock()
        self._initialized = True

    def load_model(self, checkpoint_path: Optional[Path] = None) -> None:
        """
        Load the trained ResNet50 model checkpoint and initialize Grad-CAM.
        Executed once during application startup lifespan.
        """
        with self._inference_lock:
            ckpt_path = Path(checkpoint_path) if checkpoint_path else settings.CHECKPOINT_PATH

            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"Model checkpoint not found at {ckpt_path}. "
                    "Ensure Stage 3 training checkpoint is present."
                )

            logger.info("Initializing ResNet50 model architecture (3 classes)...")
            self.model = ResNet50BrainTumor(num_classes=settings.NUM_CLASSES, pretrained=False)

            logger.info(f"Loading checkpoint weights from {ckpt_path} onto {self.device}...")
            checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)

            if "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)

            self.model.to(self.device)
            self.model.eval()

            # Record checkpoint metadata
            self.checkpoint_metadata = {
                "epoch": checkpoint.get("epoch"),
                "val_f1": checkpoint.get("val_f1"),
                "val_acc": checkpoint.get("val_acc"),
                "val_loss": checkpoint.get("val_loss"),
            }

            # Initialize reusable Grad-CAM targeting final residual block layer4[-1]
            target_layer = self.model.model.layer4[-1]
            self.gradcam = GradCAM(self.model, target_layer, device=self.device)

            self.is_loaded = True
            logger.info(
                f"Model successfully loaded. Checkpoint Epoch: {self.checkpoint_metadata.get('epoch')}, "
                f"Val F1: {self.checkpoint_metadata.get('val_f1')}, Device: {self.device}"
            )

    def unload_model(self) -> None:
        """Clean up hooks and release GPU resources during application shutdown."""
        with self._inference_lock:
            if self.gradcam is not None:
                self.gradcam.remove_hooks()
                self.gradcam = None

            if self.model is not None:
                del self.model
                self.model = None

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self.is_loaded = False
            logger.info("Model and Grad-CAM hooks successfully unloaded.")

    def predict(
        self, input_tensor: torch.Tensor
    ) -> Tuple[int, str, float, Dict[str, float], float]:
        """
        Execute thread-safe classification forward pass.

        Args:
            input_tensor: Normalized torch.Tensor of shape (1, 3, 224, 224).

        Returns:
            Tuple of:
            - pred_index (int): 0, 1, or 2
            - pred_class_name (str): Meningioma, Glioma, or Pituitary
            - confidence (float): Highest probability in [0.0, 1.0]
            - probabilities (dict): Mapping of class name to probability
            - inference_time_ms (float): Inference duration in milliseconds
        """
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        start_time = time.perf_counter()

        with self._inference_lock:
            input_tensor = input_tensor.to(self.device)

            with torch.no_grad():
                logits = self.model(input_tensor)
                probs_tensor = torch.softmax(logits, dim=1)
                probs = probs_tensor.cpu().numpy()[0]

            pred_index = int(np.argmax(probs))
            confidence = float(probs[pred_index])
            pred_class_name = self.class_names[pred_index]

            prob_dict = {
                self.class_names[i]: float(probs[i])
                for i in range(len(self.class_names))
            }

        duration_ms = (time.perf_counter() - start_time) * 1000.0
        return pred_index, pred_class_name, confidence, prob_dict, duration_ms

    def explain(
        self,
        input_tensor: torch.Tensor,
        original_img_norm: np.ndarray,
        target_class: Optional[int] = None,
    ) -> Tuple[int, str, float, Dict[str, float], str, str, str]:
        """
        Execute thread-safe Grad-CAM generation and overlay rendering.

        Args:
            input_tensor: Normalized torch.Tensor of shape (1, 3, 224, 224).
            original_img_norm: Float32 image normalized to [0.0, 1.0] for overlay blending.
            target_class: Optional explicit class index (defaults to model's predicted class).

        Returns:
            Tuple of:
            - pred_index (int)
            - pred_class_name (str)
            - confidence (float)
            - prob_dict (dict)
            - heatmap_base64 (str): Base64 encoded PNG of JET heatmap
            - overlay_base64 (str): Base64 encoded PNG of float32 blended overlay
            - target_class_name (str): Class explained
        """
        if not self.is_loaded or self.model is None or self.gradcam is None:
            raise RuntimeError("Model or GradCAM is not initialized.")

        with self._inference_lock:
            input_tensor = input_tensor.to(self.device)

            # Compute prediction first to identify predicted class and probabilities
            with torch.no_grad():
                logits = self.model(input_tensor)
                probs_tensor = torch.softmax(logits, dim=1)
                probs = probs_tensor.cpu().numpy()[0]

            pred_index = int(np.argmax(probs))
            confidence = float(probs[pred_index])
            pred_class_name = self.class_names[pred_index]

            prob_dict = {
                self.class_names[i]: float(probs[i])
                for i in range(len(self.class_names))
            }

            # By default, Grad-CAM explains the model's prediction
            actual_target_idx = pred_index if target_class is None else target_class
            target_class_name = self.class_names[actual_target_idx]

            # Generate Grad-CAM heatmap using the reusable GradCAM module
            heatmap = self.gradcam.generate_cam(input_tensor, target_class=actual_target_idx)

            # Render colored JET heatmap
            heatmap_8bit = (heatmap * 255.0).astype(np.uint8)
            heatmap_bgr = cv2.applyColorMap(heatmap_8bit, cv2.COLORMAP_JET)

            # Render float32 blended overlay
            overlay_float = GradCAM.overlay_heatmap_on_image(
                original_img=original_img_norm,
                heatmap=heatmap,
                alpha=settings.GRADCAM_ALPHA,
                colormap=cv2.COLORMAP_JET,
            )
            overlay_8bit = (overlay_float * 255.0).astype(np.uint8)

            # Serialize to base64 PNGs
            success_hm, buf_hm = cv2.imencode(".png", heatmap_bgr)
            if not success_hm:
                raise RuntimeError("Failed to encode Grad-CAM heatmap to PNG.")
            heatmap_base64 = base64.b64encode(buf_hm).decode("utf-8")

            success_ov, buf_ov = cv2.imencode(".png", overlay_8bit)
            if not success_ov:
                raise RuntimeError("Failed to encode Grad-CAM overlay to PNG.")
            overlay_base64 = base64.b64encode(buf_ov).decode("utf-8")

            return (
                pred_index,
                pred_class_name,
                confidence,
                prob_dict,
                heatmap_base64,
                overlay_base64,
                target_class_name,
            )


# Global singleton instance
model_service = ModelService()
