# NeuroScan AI: FastAPI Backend Documentation 🚀🧠

## 1. Overview
The NeuroScan AI backend is a clean, modular, high-performance **FastAPI** service that exposes the trained ResNet50 brain tumor classification model (`checkpoints/best_model.pth`) and Grad-CAM explainability pipeline through standard REST API endpoints.

It strictly reuses the existing model architecture, checkpoint weights, preprocessing normalization, and Grad-CAM module without duplication or modification.

---

## 2. Backend Directory Structure
```
backend/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app instance, CORS middleware, lifespan, exception handlers
│   ├── config.py            # App settings (checkpoint path, classes, limits, device)
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── prediction.py    # Pydantic models (HealthResponse, PredictionResponse, ExplainResponse, ErrorResponse)
│   ├── services/
│   │   ├── __init__.py
│   │   ├── model_service.py # Singleton model manager with threading.Lock & Grad-CAM integration
│   │   └── image_service.py # Upload validation, grayscale conversion, min-max normalization, eval transforms
│   └── api/
│       ├── __init__.py
│       └── routes.py        # /health, /predict, and /explain route handlers
└── tests/
    └── test_api.py          # Comprehensive pytest suite with TestClient & actual checkpoint integration
```

---

## 3. Core Architectural Services

### A. ModelService (`backend/app/services/model_service.py`)
- **Singleton Pattern**: Loads `checkpoints/best_model.pth` exactly once during application startup lifespan.
- **Thread Safety & Process-Local Lock**: Uses a re-entrant `threading.Lock` (`_inference_lock`) across inference and Grad-CAM generation to prevent PyTorch hook state race conditions from concurrent requests within the process.
  - *Process-Local Limitation*: This lock is strictly process-local. It does not synchronize GPU operations across separate operating system processes.
  - *Multi-Worker Concurrency*: Multi-worker GPU deployment (`uvicorn --workers > 1`) on a single GPU is unsupported without additional external coordination (e.g., centralized request queues, IPC, or Redis).
- **Resource Management**: Attaches Grad-CAM hooks to `model.model.layer4[-1]` and cleans them up cleanly during shutdown (`unload_model()`).

### B. ImageService (`backend/app/services/image_service.py`)
- **Stateless Processing**: Validates file size (max 10 MB) and extension (`.png`, `.jpg`, `.jpeg`).
- **Memory-Only Handling**: Decodes uploaded bytes in-memory using PIL without persistent disk writes.
- **Strict Preprocessing Alignment**: Converts images to grayscale (`L` mode), applies min-max normalization to $[0.0, 1.0]$, stacks to 3 channels, and applies evaluation transforms (`Resize(224, 224)` + ImageNet Normalization).

---

## 4. REST API Endpoints & Security (Stages 8.1 & 8.2)

### Authentication & API Security (Stage 8.1)
- **Header-Based Authentication**: Protected inference endpoints (`POST /predict` and `POST /explain`) require a valid API key passed in the `X-API-Key` header.
- **Constant-Time Comparison**: Server-side validation uses `secrets.compare_digest()` to evaluate supplied keys against `NEUROSCAN_API_KEY` in constant time, preventing timing side-channel attacks.
- **Fail-Safe Closure**: If `API_KEY_ENABLED=True` but no `NEUROSCAN_API_KEY` is configured in the environment, the backend rejects all protected requests with HTTP 401 Unauthorized.
- **Public Health Endpoint**: `GET /health` remains publicly accessible without authentication, exposing basic system health, model load status, and device metadata.
- **Standardized Error Responses**: Missing, empty, or invalid API keys return HTTP 401 Unauthorized with `WWW-Authenticate: ApiKey` headers and descriptive JSON error details.
- **Client-Side Environment Notice**: Frontend client requests forward `VITE_NEUROSCAN_API_KEY`. In accordance with client security principles, client-embedded keys are visible in public browser bundles and are intended for development/internal prototypes only, not public production.

### Rate Limiting & Request Protection (Stage 8.2)
- **Process-Local In-Memory Rate Limiting (`slowapi`)**: Protects inference endpoints against resource exhaustion and denial-of-service (DoS) from rapid forward passes or Grad-CAM backprop computation.
  - `POST /predict`: Default `10/minute` per client IP (configurable via `RATE_LIMIT_PREDICT`).
  - `POST /explain`: Default `5/minute` per client IP (configurable via `RATE_LIMIT_EXPLAIN`).
  - Toggleable via `RATE_LIMIT_ENABLED` (boolean, defaults to `true`).
  - Returns **HTTP 429 Too Many Requests** with `error_code: "RATE_LIMIT_EXCEEDED"`.
  - **Single-Worker Prototype Notice**: In-memory rate limiting is process-local. It applies cleanly to single-worker Uvicorn prototype deployments. A distributed multi-worker production deployment would require centralized state storage (e.g., Redis).
- **Chunked Upload Streaming Protection**:
  - Rejects oversized uploads with **HTTP 413 Content Too Large** (max 10 MB).
  - Performs early `Content-Length` header inspection for immediate fast-path rejection before reading upload bytes into RAM.
  - Reads data in 64 KB streaming chunks to enforce byte limits even when headers are missing or spoofed, preventing memory exhaustion.
  - Rejects empty uploads with HTTP 400 Bad Request and guarantees clean descriptor cleanup in `finally` blocks.
- **CORS Hardening (Least Privilege)**:
  - Origins strictly restricted to local frontend development origins: `http://localhost:3000`, `http://localhost:5173`, `http://127.0.0.1:3000`, `http://127.0.0.1:5173`.
  - Allowed methods restricted strictly to `["GET", "POST", "OPTIONS"]` (no wildcards).
  - Allowed headers restricted strictly to `["Content-Type", "X-API-Key"]` (no wildcards).

### `GET /health`
- **Description**: Returns operational status, model load status, active compute device (CUDA/CPU), checkpoint epoch, and validation macro F1 score. Publicly accessible without authentication.
- **Response Example**:
  ```json
  {
    "status": "healthy",
    "model_loaded": true,
    "device": "cuda",
    "model_name": "ResNet50BrainTumor",
    "checkpoint_epoch": 14,
    "val_macro_f1": 0.9630
  }
  ```

### `POST /predict`
- **Description**: Accepts a multipart image file upload (`file`), requires a valid `X-API-Key` header, runs validation and preprocessing, and returns 3-class classification probabilities and prediction confidence.
- **Headers**:
  - `X-API-Key`: Secret API key (required when authentication is enabled).
- **Response Example (200 OK)**:
  ```json
  {
    "predicted_class": "Glioma",
    "predicted_class_index": 1,
    "confidence": 0.9842,
    "probabilities": {
      "Meningioma": 0.0102,
      "Glioma": 0.9842,
      "Pituitary": 0.0056
    },
    "model_name": "ResNet50BrainTumor",
    "inference_time_ms": 24.50
  }
  ```
- **Error Responses**:
  - `401 Unauthorized`: Missing or invalid `X-API-Key` header.
  - `400 Bad Request`: Invalid image file, unsupported extension, empty file, or corrupt bytes.
  - `413 Request Entity Too Large`: File exceeds 10 MB limit.
  - `503 Service Unavailable`: Model checkpoint not loaded.

### `POST /explain`
- **Description**: Accepts a brain MRI scan, requires a valid `X-API-Key` header, runs prediction, computes Grad-CAM visual localization heatmaps targeting the predicted class (or specified `target_class`), and returns base64-encoded PNGs of the JET heatmap and float32 blended overlay.
- **Headers**:
  - `X-API-Key`: Secret API key (required when authentication is enabled).
- **Query Parameters**:
  - `target_class` (optional, integer `0`, `1`, or `2`): Explicit class index to explain. If omitted, explains the model's highest-confidence predicted class.
- **Response Example (200 OK)**:
  ```json
  {
    "predicted_class": "Glioma",
    "predicted_class_index": 1,
    "confidence": 0.9842,
    "probabilities": {
      "Meningioma": 0.0102,
      "Glioma": 0.9842,
      "Pituitary": 0.0056
    },
    "heatmap_base64": "iVBORw0KGgoAAAANSUhEUgAA...",
    "overlay_base64": "iVBORw0KGgoAAAANSUhEUgAA...",
    "model_name": "ResNet50BrainTumor",
    "target_class_explained": "Glioma",
    "disclaimer": "Educational and research prototype only. This educational prototype has not been assessed or designed to demonstrate compliance with HIPAA or other healthcare regulatory and privacy frameworks. It should not be used to process identifiable patient information."
  }
  ```
- **Error Responses**:
  - `401 Unauthorized`: Missing or invalid `X-API-Key` header.
  - `400 Bad Request`: Invalid image format or invalid `target_class` index.
  - `413 Request Entity Too Large`: File exceeds 10 MB limit.
  - `503 Service Unavailable`: Model checkpoint not loaded.

---

## 5. Starting the Server Locally
To launch the FastAPI backend development server:
```powershell
.venv\Scripts\python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

- **Interactive Swagger UI**: `http://127.0.0.1:8000/docs`
- **Alternative ReDoc UI**: `http://127.0.0.1:8000/redoc`

---

## 6. Running Tests
To run the automated backend test suite with pytest:
```powershell
.venv\Scripts\python -m pytest backend/tests/test_api.py -v
```
