"""
NeuroScan AI - Pydantic Request & Response Schemas
"""

from typing import Dict, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response schema for GET /health endpoint."""
    status: str = Field(..., description="Overall health status of the API service")
    model_loaded: bool = Field(..., description="Whether the PyTorch model checkpoint is successfully loaded")
    device: str = Field(..., description="Active compute device (e.g., 'cuda:0' or 'cpu')")
    model_name: str = Field(..., description="Name of the underlying architecture")
    checkpoint_epoch: Optional[int] = Field(None, description="Training epoch of loaded checkpoint")
    val_macro_f1: Optional[float] = Field(None, description="Validation Macro F1 of checkpoint")


class PredictionResponse(BaseModel):
    """Response schema for POST /predict endpoint."""
    predicted_class: str = Field(..., description="Class name with the highest predicted probability")
    predicted_class_index: int = Field(..., description="Zero-based index of predicted class (0=Meningioma, 1=Glioma, 2=Pituitary)")
    confidence: float = Field(..., description="Softmax confidence score for predicted class [0.0, 1.0]")
    probabilities: Dict[str, float] = Field(..., description="Softmax probabilities for each of the 3 classes")
    model_name: str = Field(..., description="Name of model used for inference")
    inference_time_ms: Optional[float] = Field(None, description="Inference execution time in milliseconds")


class ExplainResponse(BaseModel):
    """Response schema for POST /explain endpoint."""
    predicted_class: str = Field(..., description="Class name with highest predicted probability")
    predicted_class_index: int = Field(..., description="Zero-based class index")
    confidence: float = Field(..., description="Confidence score for predicted class")
    probabilities: Dict[str, float] = Field(..., description="Class probability distribution")
    heatmap_base64: str = Field(..., description="Base64-encoded PNG image of Grad-CAM JET heatmap")
    overlay_base64: str = Field(..., description="Base64-encoded PNG image of float32 blended Grad-CAM overlay")
    model_name: str = Field(..., description="Name of model used for inference")
    target_class_explained: str = Field(..., description="Class for which Grad-CAM gradients were computed")
    disclaimer: str = Field(..., description="Clinical and scientific disclaimer")


class ErrorResponse(BaseModel):
    """Standardized error response payload."""
    detail: str = Field(..., description="Human-readable explanation of error")
    error_code: Optional[str] = Field(None, description="Machine-readable error classification code")
