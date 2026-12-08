"""
NeuroScan AI - API Endpoints
Implements /health, /predict, and /explain endpoints for brain tumor classification and Grad-CAM explainability.
"""

import logging
from typing import Optional
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status

from backend.app.api.auth import verify_api_key
from backend.app.api.limiter import limiter
from backend.app.config import settings
from backend.app.schemas.prediction import (
    ErrorResponse,
    ExplainResponse,
    HealthResponse,
    PredictionResponse,
)
from backend.app.services.image_service import image_service
from backend.app.services.model_service import model_service

logger = logging.getLogger(__name__)

router = APIRouter()


async def read_and_validate_upload(request: Request, file: UploadFile) -> bytes:
    """
    Safely stream and validate uploaded file bytes against maximum allowed file size.

    Security guarantees:
    - Early rejection if Content-Length header exceeds MAX_FILE_SIZE_BYTES.
    - Chunk-based streaming (64 KB) to enforce byte limit without loading unbounded data into RAM.
    - Rejects empty uploads.
    - Ensures file descriptor is cleanly closed.
    """
    # 1. Early Content-Length check if provided by client/proxy
    content_length_header = request.headers.get("content-length")
    if content_length_header:
        try:
            content_length = int(content_length_header)
            if content_length > settings.MAX_FILE_SIZE_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"File exceeds maximum allowed size of {settings.MAX_FILE_SIZE_BYTES / (1024 * 1024):.0f}MB.",
                )
        except ValueError:
            pass

    # 2. Chunk-based streaming read with size guard
    chunk_size = 64 * 1024  # 64 KB
    buffer = bytearray()
    total_bytes = 0

    try:
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > settings.MAX_FILE_SIZE_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"File exceeds maximum allowed size of {settings.MAX_FILE_SIZE_BYTES / (1024 * 1024):.0f}MB.",
                )
            buffer.extend(chunk)
    finally:
        await file.close()

    if total_bytes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    return bytes(buffer)


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service Health Check",
    description="Returns the runtime health, model load status, and device metadata.",
    responses={
        200: {"description": "Service is operational"},
        503: {"model": ErrorResponse, "description": "Model weights unavailable"},
    },
)
async def health_check():
    """Health check endpoint reporting model status and execution environment."""
    is_ready = model_service.is_loaded
    meta = model_service.checkpoint_metadata

    return HealthResponse(
        status="healthy" if is_ready else "degraded",
        model_loaded=is_ready,
        device=str(model_service.device),
        model_name=settings.MODEL_NAME,
        checkpoint_epoch=meta.get("epoch"),
        val_macro_f1=meta.get("val_f1"),
    )


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Classify Brain MRI Scan",
    description="Accepts a multipart PNG/JPEG brain MRI image and returns predicted tumor class and probabilities.",
    dependencies=[Depends(verify_api_key)],
    responses={
        200: {"description": "Successful classification"},
        400: {"model": ErrorResponse, "description": "Invalid image file, unsupported format, or corrupt data"},
        401: {"model": ErrorResponse, "description": "Unauthorized - Missing or invalid API key"},
        413: {"model": ErrorResponse, "description": "File exceeds maximum upload size (10 MB)"},
        429: {"model": ErrorResponse, "description": "Too Many Requests - Rate limit exceeded"},
        503: {"model": ErrorResponse, "description": "Model is not loaded"},
    },
)
@limiter.limit(lambda: settings.RATE_LIMIT_PREDICT)
async def predict_tumor(
    request: Request,
    file: UploadFile = File(..., description="Brain MRI scan in PNG or JPEG format"),
):
    """
    Accept an uploaded brain MRI scan, run preprocessing, and return 3-class classification probabilities.
    Requires valid API key authentication via the X-API-Key header.
    Protected by in-memory rate limiting and upload size streaming validation.
    """
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Please ensure checkpoints/best_model.pth exists.",
        )

    # Safely stream and validate uploaded file bytes
    file_bytes = await read_and_validate_upload(request, file)

    # Validate and preprocess image
    try:
        transformed_tensor, _ = image_service.validate_and_preprocess(
            file_bytes=file_bytes, filename=file.filename or "uploaded_image.png"
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve),
        )
    except Exception as e:
        logger.error(f"Unexpected image preprocessing error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Image decoding failed: {str(e)}",
        )

    # Execute thread-safe inference
    try:
        pred_idx, pred_class, confidence, prob_dict, duration_ms = model_service.predict(
            transformed_tensor
        )
    except Exception as e:
        logger.error(f"Inference execution error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error occurred during model forward pass.",
        )

    return PredictionResponse(
        predicted_class=pred_class,
        predicted_class_index=pred_idx,
        confidence=round(confidence, 4),
        probabilities={k: round(v, 4) for k, v in prob_dict.items()},
        model_name=settings.MODEL_NAME,
        inference_time_ms=round(duration_ms, 2),
    )


@router.post(
    "/explain",
    response_model=ExplainResponse,
    summary="Generate Grad-CAM Explanation",
    description="Accepts a brain MRI scan and generates a prediction-targeted Grad-CAM heatmap and blended overlay.",
    dependencies=[Depends(verify_api_key)],
    responses={
        200: {"description": "Grad-CAM explanation generated successfully"},
        400: {"model": ErrorResponse, "description": "Invalid image file or format"},
        401: {"model": ErrorResponse, "description": "Unauthorized - Missing or invalid API key"},
        413: {"model": ErrorResponse, "description": "File exceeds maximum upload size (10 MB)"},
        429: {"model": ErrorResponse, "description": "Too Many Requests - Rate limit exceeded"},
        503: {"model": ErrorResponse, "description": "Model is not loaded"},
    },
)
@limiter.limit(lambda: settings.RATE_LIMIT_EXPLAIN)
async def explain_tumor(
    request: Request,
    file: UploadFile = File(..., description="Brain MRI scan in PNG or JPEG format"),
    target_class: Optional[int] = None,
):
    """
    Accept an uploaded brain MRI scan, predict tumor class, and compute Grad-CAM
    visual localization heatmaps and float32 overlays encoded as base64 PNGs.
    Requires valid API key authentication via the X-API-Key header.
    Protected by in-memory rate limiting and upload size streaming validation.
    """
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Please ensure checkpoints/best_model.pth exists.",
        )

    if target_class is not None and (target_class < 0 or target_class >= settings.NUM_CLASSES):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid target_class {target_class}. Must be an integer between 0 and {settings.NUM_CLASSES - 1}.",
        )

    # Safely stream and validate uploaded file bytes
    file_bytes = await read_and_validate_upload(request, file)

    # Validate and preprocess image
    try:
        transformed_tensor, original_norm = image_service.validate_and_preprocess(
            file_bytes=file_bytes, filename=file.filename or "uploaded_image.png"
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve),
        )
    except Exception as e:
        logger.error(f"Image preprocessing error in /explain: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Image decoding failed: {str(e)}",
        )

    # Execute thread-safe Grad-CAM generation
    try:
        (
            pred_idx,
            pred_class,
            confidence,
            prob_dict,
            heatmap_b64,
            overlay_b64,
            target_class_name,
        ) = model_service.explain(
            input_tensor=transformed_tensor,
            original_img_norm=original_norm,
            target_class=target_class,  # Explains target_class if specified, else model's predicted class
        )
    except Exception as e:
        logger.error(f"Grad-CAM explanation error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error occurred during Grad-CAM computation.",
        )

    return ExplainResponse(
        predicted_class=pred_class,
        predicted_class_index=pred_idx,
        confidence=round(confidence, 4),
        probabilities={k: round(v, 4) for k, v in prob_dict.items()},
        heatmap_base64=heatmap_b64,
        overlay_base64=overlay_b64,
        model_name=settings.MODEL_NAME,
        target_class_explained=target_class_name,
        disclaimer=settings.DISCLAIMER,
    )
