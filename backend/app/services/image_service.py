"""
NeuroScan AI - Image Processing Service
Validates uploaded image files, processes grayscale conversion, min-max normalization,
and applies evaluation transforms for ResNet50 inference.
"""

import io
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

# Ensure repository root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import settings
from src.data.torch_dataset import get_eval_transforms


class ImageService:
    """
    Service handling image decoding, validation, normalization, and tensor preparation.
    Strictly reuses the validation preprocessing pipeline from the training pipeline.
    """

    @staticmethod
    def validate_and_preprocess(file_bytes: bytes, filename: str) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Validate uploaded file bytes, decode image, convert to grayscale,
        min-max normalize to [0.0, 1.0], and apply evaluation transforms.

        Args:
            file_bytes: Raw bytes uploaded via multipart form.
            filename: Original filename (for extension check).

        Returns:
            Tuple of:
            - transformed_tensor (torch.Tensor): Batched tensor of shape (1, 3, 224, 224) ready for model.
            - original_img_norm (np.ndarray): 2D numpy array of shape (H, W) normalized to [0.0, 1.0] for Grad-CAM overlay.
        """
        # 1. Check file size
        if len(file_bytes) == 0:
            raise ValueError("Uploaded file is empty.")

        if len(file_bytes) > settings.MAX_FILE_SIZE_BYTES:
            raise ValueError(
                f"Uploaded file exceeds maximum allowed size of "
                f"{settings.MAX_FILE_SIZE_BYTES / (1024 * 1024):.1f} MB."
            )

        # 2. Check file extension
        ext = Path(filename).suffix.lower()
        if ext not in settings.ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension '{ext}'. "
                f"Allowed extensions are: {', '.join(settings.ALLOWED_EXTENSIONS)}"
            )

        # 3. Decode image using PIL
        try:
            image_stream = io.BytesIO(file_bytes)
            pil_img = Image.open(image_stream)
            pil_img.verify()  # Verify integrity
            
            # Re-open after verify (PIL requirement)
            image_stream.seek(0)
            pil_img = Image.open(image_stream)
        except (UnidentifiedImageError, Exception) as e:
            raise ValueError(f"Failed to decode uploaded image: {str(e)}")

        # 4. Convert to grayscale (L mode) to match Figshare MRI scan characteristics
        pil_gray = pil_img.convert("L")
        img_np = np.array(pil_gray, dtype=np.float32)

        # 5. Min-max normalization to [0.0, 1.0] (matching dataset loader)
        img_min = float(img_np.min())
        img_max = float(img_np.max())
        if img_max > img_min:
            img_norm = (img_np - img_min) / (img_max - img_min)
        else:
            # Handle constant/blank images safely without division by zero
            img_norm = np.zeros_like(img_np, dtype=np.float32)

        # 6. Convert single-channel grayscale to 3-channel tensor (3, H, W)
        img_3ch = np.stack([img_norm, img_norm, img_norm], axis=0)
        img_tensor = torch.from_numpy(img_3ch).float().unsqueeze(0)  # Shape: (1, 3, H, W)

        # 7. Apply exact evaluation transforms (Resize to 224x224, ImageNet Normalize)
        eval_transform = get_eval_transforms()
        transformed_tensor = eval_transform(img_tensor)

        return transformed_tensor, img_norm


# Global singleton helper instance
image_service = ImageService()
