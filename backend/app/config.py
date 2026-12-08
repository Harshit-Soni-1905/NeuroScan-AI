"""
NeuroScan AI - Application Configuration Settings
"""

import os
from pathlib import Path
from typing import List, Optional
import torch

# Base project directory (2 levels up from backend/app/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

# Explicitly load root .env file if it exists before calling os.getenv()
try:
    from dotenv import load_dotenv
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH)
    else:
        load_dotenv()
except ImportError:
    pass


class Settings:
    """Application settings and configuration parameters."""

    # Project metadata
    PROJECT_NAME: str = "NeuroScan AI"
    PROJECT_DESCRIPTION: str = (
        "Brain MRI Tumor Classification and Grad-CAM Explainable AI (XAI) System"
    )
    VERSION: str = "1.0.0"

    # API Security & Authentication Settings
    API_KEY_HEADER_NAME: str = "X-API-Key"
    NEUROSCAN_API_KEY: Optional[str] = os.getenv("NEUROSCAN_API_KEY", None)
    API_KEY_ENABLED: bool = os.getenv("API_KEY_ENABLED", "true").lower() in (
        "true",
        "1",
        "t",
        "yes",
    )

    # In-Memory Rate Limiting Settings (Stage 8.2)
    # Note: In-memory rate limiting is process-local and suitable for single-worker prototypes.
    RATE_LIMIT_ENABLED: bool = os.getenv("RATE_LIMIT_ENABLED", "true").lower() in (
        "true",
        "1",
        "t",
        "yes",
    )
    RATE_LIMIT_PREDICT: str = os.getenv("RATE_LIMIT_PREDICT", "10/minute")
    RATE_LIMIT_EXPLAIN: str = os.getenv("RATE_LIMIT_EXPLAIN", "5/minute")

    # Model and Weights
    CHECKPOINT_PATH: Path = PROJECT_ROOT / "checkpoints" / "best_model.pth"
    MODEL_NAME: str = "ResNet50BrainTumor"
    NUM_CLASSES: int = 3
    CLASS_NAMES: List[str] = ["Meningioma", "Glioma", "Pituitary"]

    # Class definitions for clinical context
    CLASS_DESCRIPTIONS = {
        "Meningioma": "Tumor arising from the meninges (membranes surrounding brain and spinal cord).",
        "Glioma": "Tumor originating from glial supportive tissue of the brain.",
        "Pituitary": "Tumor developing in the pituitary gland at the base of the brain.",
    }

    # Device configuration
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Grad-CAM settings
    GRADCAM_ALPHA: float = 0.4
    TARGET_LAYER_NAME: str = "model.layer4[-1]"

    # Upload validation settings
    MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB limit
    ALLOWED_EXTENSIONS: set = {".png", ".jpg", ".jpeg"}
    ALLOWED_CONTENT_TYPES: set = {
        "image/png",
        "image/jpeg",
        "image/jpg",
    }

    # CORS settings (restricted strictly to local frontend development origins)
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
    ]

    # Clinical & Educational Disclaimer
    DISCLAIMER: str = (
        "Educational and research prototype only. NeuroScan AI is not certified as a medical diagnostic device. "
        "Grad-CAM visual localization indicates convolutional activation correlation, not definitive lesion segmentation."
    )


settings = Settings()
