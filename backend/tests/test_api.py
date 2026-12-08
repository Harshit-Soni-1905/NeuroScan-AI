"""
NeuroScan AI - FastAPI Backend Test Suite
Tests health, model loading, predictions, explanations, error handling, and unsupported file types.
Uses FastAPI TestClient and pytest.
"""

import sys
from pathlib import Path
import io
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.api.limiter import limiter
from backend.app.config import settings
from backend.app.main import app
from backend.app.services.model_service import model_service

TEST_API_KEY = "test-secret-neuroscan-key-2026"


@pytest.fixture(autouse=True)
def configure_test_environment():
    """Ensure test environment has predictable API key and rate limit settings."""
    orig_key = settings.NEUROSCAN_API_KEY
    orig_enabled = settings.API_KEY_ENABLED
    orig_rl_enabled = limiter.enabled
    orig_rl_predict = settings.RATE_LIMIT_PREDICT
    orig_rl_explain = settings.RATE_LIMIT_EXPLAIN

    settings.NEUROSCAN_API_KEY = TEST_API_KEY
    settings.API_KEY_ENABLED = True
    limiter.enabled = True
    limiter.reset()

    yield

    settings.NEUROSCAN_API_KEY = orig_key
    settings.API_KEY_ENABLED = orig_enabled
    limiter.enabled = orig_rl_enabled
    settings.RATE_LIMIT_PREDICT = orig_rl_predict
    settings.RATE_LIMIT_EXPLAIN = orig_rl_explain
    limiter.reset()


@pytest.fixture
def auth_headers():
    """Valid authentication header dictionary."""
    return {"X-API-Key": TEST_API_KEY}


@pytest.fixture(scope="module")
def client():
    """TestClient fixture with model loaded for integration testing."""
    if not model_service.is_loaded:
        try:
            model_service.load_model()
        except Exception as e:
            pytest.skip(f"Skipping API integration tests: Model checkpoint could not be loaded ({e})")
    
    with TestClient(app) as c:
        yield c


@pytest.fixture
def synthetic_png_bytes():
    """Generate a valid small synthetic PNG image in memory."""
    img = Image.fromarray(np.random.randint(0, 255, (224, 224), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


class TestFastAPIBackend:
    """TestSuite for NeuroScan AI FastAPI backend."""

    def test_health_endpoint(self, client):
        """Test GET /health is publicly accessible without any authentication."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert data["model_loaded"] is True
        assert data["model_name"] == "ResNet50BrainTumor"
        assert "device" in data

    # --------------------------------------------------------------------------
    # Authentication & Authorization Tests (Stage 8.1)
    # --------------------------------------------------------------------------

    def test_predict_missing_api_key_returns_401(self, client, synthetic_png_bytes):
        """Test POST /predict returns 401 Unauthorized when X-API-Key header is absent."""
        files = {"file": ("test_mri.png", synthetic_png_bytes, "image/png")}
        response = client.post("/predict", files=files)

        assert response.status_code == 401
        assert response.headers.get("WWW-Authenticate") == "ApiKey"
        data = response.json()
        assert "detail" in data
        assert "Missing API key" in data["detail"]

    def test_explain_missing_api_key_returns_401(self, client, synthetic_png_bytes):
        """Test POST /explain returns 401 Unauthorized when X-API-Key header is absent."""
        files = {"file": ("test_mri.png", synthetic_png_bytes, "image/png")}
        response = client.post("/explain", files=files)

        assert response.status_code == 401
        assert response.headers.get("WWW-Authenticate") == "ApiKey"
        data = response.json()
        assert "detail" in data
        assert "Missing API key" in data["detail"]

    def test_predict_invalid_api_key_returns_401(self, client, synthetic_png_bytes):
        """Test POST /predict returns 401 Unauthorized when an incorrect API key is provided."""
        files = {"file": ("test_mri.png", synthetic_png_bytes, "image/png")}
        headers = {"X-API-Key": "completely-invalid-key-attempt"}
        response = client.post("/predict", files=files, headers=headers)

        assert response.status_code == 401
        assert response.headers.get("WWW-Authenticate") == "ApiKey"
        data = response.json()
        assert "detail" in data
        assert "Invalid API key provided" in data["detail"]

    def test_explain_invalid_api_key_returns_401(self, client, synthetic_png_bytes):
        """Test POST /explain returns 401 Unauthorized when an incorrect API key is provided."""
        files = {"file": ("test_mri.png", synthetic_png_bytes, "image/png")}
        headers = {"X-API-Key": "invalid-secret-key-probe"}
        response = client.post("/explain", files=files, headers=headers)

        assert response.status_code == 401
        assert response.headers.get("WWW-Authenticate") == "ApiKey"
        data = response.json()
        assert "detail" in data
        assert "Invalid API key provided" in data["detail"]

    def test_predict_empty_api_key_header_returns_401(self, client, synthetic_png_bytes):
        """Test POST /predict returns 401 Unauthorized when X-API-Key is blank or whitespace."""
        files = {"file": ("test_mri.png", synthetic_png_bytes, "image/png")}
        headers = {"X-API-Key": "   "}
        response = client.post("/predict", files=files, headers=headers)

        assert response.status_code == 401
        assert "detail" in response.json()
        assert "Missing API key" in response.json()["detail"]

    def test_server_unconfigured_key_fails_closed_401(self, client, synthetic_png_bytes):
        """Test fail-safe closure: 401 when auth is enabled but server has no configured key."""
        orig_key = settings.NEUROSCAN_API_KEY
        try:
            settings.NEUROSCAN_API_KEY = None
            files = {"file": ("test_mri.png", synthetic_png_bytes, "image/png")}
            headers = {"X-API-Key": "any-key"}
            response = client.post("/predict", files=files, headers=headers)

            assert response.status_code == 401
            assert "improperly configured" in response.json()["detail"]
        finally:
            settings.NEUROSCAN_API_KEY = orig_key

    def test_auth_disabled_allows_unauthenticated_access(self, client, synthetic_png_bytes):
        """Test that when API_KEY_ENABLED is False, endpoints are accessible without headers."""
        orig_enabled = settings.API_KEY_ENABLED
        try:
            settings.API_KEY_ENABLED = False
            files = {"file": ("test_mri.png", synthetic_png_bytes, "image/png")}
            response = client.post("/predict", files=files)

            assert response.status_code == 200
            assert "predicted_class" in response.json()
        finally:
            settings.API_KEY_ENABLED = orig_enabled

    # --------------------------------------------------------------------------
    # Inference & Explanation Tests with Valid Authentication
    # --------------------------------------------------------------------------

    def test_predict_endpoint_valid_image(self, client, synthetic_png_bytes, auth_headers):
        """Test POST /predict with a valid synthetic PNG MRI scan and valid API key."""
        files = {"file": ("test_mri.png", synthetic_png_bytes, "image/png")}
        response = client.post("/predict", files=files, headers=auth_headers)

        assert response.status_code == 200
        data = response.json()

        assert "predicted_class" in data
        assert data["predicted_class"] in ["Meningioma", "Glioma", "Pituitary"]
        assert "predicted_class_index" in data
        assert data["predicted_class_index"] in [0, 1, 2]
        assert "confidence" in data
        assert 0.0 <= data["confidence"] <= 1.0
        assert "probabilities" in data
        assert len(data["probabilities"]) == 3
        assert "inference_time_ms" in data
        assert data["inference_time_ms"] > 0.0

    def test_explain_endpoint_valid_image(self, client, synthetic_png_bytes, auth_headers):
        """Test POST /explain returns Grad-CAM heatmaps and overlays with valid API key."""
        files = {"file": ("test_mri.png", synthetic_png_bytes, "image/png")}
        response = client.post("/explain", files=files, headers=auth_headers)

        assert response.status_code == 200
        data = response.json()

        assert "predicted_class" in data
        assert "confidence" in data
        assert "probabilities" in data
        assert "heatmap_base64" in data
        assert len(data["heatmap_base64"]) > 0
        assert "overlay_base64" in data
        assert len(data["overlay_base64"]) > 0
        assert "target_class_explained" in data
        assert "disclaimer" in data

    def test_explain_custom_target_class(self, client, synthetic_png_bytes, auth_headers):
        """Test POST /explain with explicit target_class query parameter."""
        files = {"file": ("test_mri.png", synthetic_png_bytes, "image/png")}
        response = client.post("/explain?target_class=1", files=files, headers=auth_headers)

        assert response.status_code == 200
        data = response.json()
        assert data["target_class_explained"] == "Glioma"

    def test_explain_invalid_target_class(self, client, synthetic_png_bytes, auth_headers):
        """Test POST /explain returns 400 for out-of-bounds target_class."""
        files = {"file": ("test_mri.png", synthetic_png_bytes, "image/png")}
        response = client.post("/explain?target_class=99", files=files, headers=auth_headers)

        assert response.status_code == 400
        assert "Invalid target_class" in response.json()["detail"]

    # --------------------------------------------------------------------------
    # Error Handling & Validation Tests
    # --------------------------------------------------------------------------

    def test_predict_unsupported_file_type(self, client, auth_headers):
        """Test POST /predict rejects unsupported file types (e.g. .txt)."""
        txt_bytes = b"Not an image file contents"
        files = {"file": ("document.txt", txt_bytes, "text/plain")}
        response = client.post("/predict", files=files, headers=auth_headers)

        assert response.status_code == 400
        data = response.json()
        assert "detail" in data
        assert "Unsupported file extension" in data["detail"]

    def test_predict_empty_file(self, client, auth_headers):
        """Test POST /predict rejects empty file uploads."""
        files = {"file": ("empty.png", b"", "image/png")}
        response = client.post("/predict", files=files, headers=auth_headers)

        assert response.status_code == 400
        data = response.json()
        assert "detail" in data

    def test_predict_malformed_image(self, client, auth_headers):
        """Test POST /predict rejects malformed image bytes."""
        files = {"file": ("corrupt.png", b"\x89PNG\r\n\x1a\nmalformed_bytes", "image/png")}
        response = client.post("/predict", files=files, headers=auth_headers)

        assert response.status_code == 400
        data = response.json()
        assert "detail" in data
        assert "Failed to decode" in data["detail"]

    def test_model_unavailable_error_handling(self, client, synthetic_png_bytes, auth_headers):
        """Test 503 response when model is not loaded."""
        original_status = model_service.is_loaded
        try:
            model_service.is_loaded = False
            files = {"file": ("test.png", synthetic_png_bytes, "image/png")}
            res_pred = client.post("/predict", files=files, headers=auth_headers)
            assert res_pred.status_code == 503
            assert "Model is not loaded" in res_pred.json()["detail"]

            res_exp = client.post("/explain", files=files, headers=auth_headers)
            assert res_exp.status_code == 503
            assert "Model is not loaded" in res_exp.json()["detail"]
        finally:
            model_service.is_loaded = original_status

    def test_real_validation_image_integration(self, client, auth_headers):
        """Test actual checkpoint integration with a real validation MRI scan."""
        import pandas as pd
        manifest_path = PROJECT_ROOT / "data" / "processed" / "manifest.csv"
        if not manifest_path.exists():
            pytest.skip("Manifest not found, skipping real validation test")

        manifest_df = pd.read_csv(manifest_path)
        val_samples = manifest_df[manifest_df["split"] == "val"].reset_index(drop=True)
        if len(val_samples) == 0:
            pytest.skip("No validation samples found")

        # Pick first validation sample
        sample_row = val_samples.iloc[0]
        raw_npy = np.load(PROJECT_ROOT / sample_row["image_path"])

        # Min-max normalize to uint8 for saving as PNG
        raw_min, raw_max = raw_npy.min(), raw_npy.max()
        norm_uint8 = (((raw_npy - raw_min) / (raw_max - raw_min + 1e-8)) * 255.0).astype(np.uint8)
        pil_img = Image.fromarray(norm_uint8)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        buf.seek(0)
        img_bytes = buf.read()

        # Call /predict
        files = {"file": ("val_sample.png", img_bytes, "image/png")}
        res = client.post("/predict", files=files, headers=auth_headers)
        assert res.status_code == 200
        pred_data = res.json()
        assert pred_data["predicted_class"] in ["Meningioma", "Glioma", "Pituitary"]
        assert pred_data["confidence"] > 0.5

        # Call /explain
        buf.seek(0)
        files = {"file": ("val_sample.png", buf.read(), "image/png")}
        exp_res = client.post("/explain", files=files, headers=auth_headers)
        assert exp_res.status_code == 200
        exp_data = exp_res.json()
        assert len(exp_data["heatmap_base64"]) > 100
        assert len(exp_data["overlay_base64"]) > 100

    # --------------------------------------------------------------------------
    # Rate Limiting Tests (Stage 8.2)
    # --------------------------------------------------------------------------

    def test_rate_limiting_predict_returns_429(self, client, synthetic_png_bytes, auth_headers):
        """Test POST /predict rate limiter enforces limit and returns HTTP 429 JSON response."""
        settings.RATE_LIMIT_PREDICT = "2/minute"
        limiter.reset()

        files1 = {"file": ("test1.png", synthetic_png_bytes, "image/png")}
        r1 = client.post("/predict", files=files1, headers=auth_headers)
        assert r1.status_code == 200

        files2 = {"file": ("test2.png", synthetic_png_bytes, "image/png")}
        r2 = client.post("/predict", files=files2, headers=auth_headers)
        assert r2.status_code == 200

        # Third request exceeds 2/minute
        files3 = {"file": ("test3.png", synthetic_png_bytes, "image/png")}
        r3 = client.post("/predict", files=files3, headers=auth_headers)
        assert r3.status_code == 429
        data = r3.json()
        assert data.get("error_code") == "RATE_LIMIT_EXCEEDED"
        assert "Rate limit exceeded" in data.get("detail", "")

    def test_rate_limiting_explain_returns_429(self, client, synthetic_png_bytes, auth_headers):
        """Test POST /explain rate limiter enforces limit and returns HTTP 429 JSON response."""
        settings.RATE_LIMIT_EXPLAIN = "1/minute"
        limiter.reset()

        files1 = {"file": ("test1.png", synthetic_png_bytes, "image/png")}
        r1 = client.post("/explain", files=files1, headers=auth_headers)
        assert r1.status_code == 200

        # Second request exceeds 1/minute
        files2 = {"file": ("test2.png", synthetic_png_bytes, "image/png")}
        r2 = client.post("/explain", files=files2, headers=auth_headers)
        assert r2.status_code == 429
        data = r2.json()
        assert data.get("error_code") == "RATE_LIMIT_EXCEEDED"
        assert "Rate limit exceeded" in data.get("detail", "")

    def test_rate_limiting_disabled_permits_requests(self, client, synthetic_png_bytes, auth_headers):
        """Test that disabling rate limiting allows requests without 429 throttling."""
        limiter.enabled = False
        settings.RATE_LIMIT_PREDICT = "1/minute"
        limiter.reset()

        for i in range(3):
            files = {"file": (f"test_{i}.png", synthetic_png_bytes, "image/png")}
            r = client.post("/predict", files=files, headers=auth_headers)
            assert r.status_code == 200

    # --------------------------------------------------------------------------
    # Upload Size Protection Tests (Stage 8.2)
    # --------------------------------------------------------------------------

    def test_upload_size_content_length_header_too_large_returns_413(self, client, auth_headers):
        """Test early rejection with 413 when Content-Length header exceeds MAX_FILE_SIZE_BYTES."""
        files = {"file": ("small.png", b"small content", "image/png")}
        headers = {**auth_headers, "Content-Length": str(15 * 1024 * 1024)}  # 15 MB header
        response = client.post("/predict", files=files, headers=headers)

        assert response.status_code == 413
        assert "maximum allowed size" in response.json().get("detail", "")

    def test_upload_size_streaming_payload_too_large_returns_413(self, client, auth_headers):
        """Test chunked streaming rejection with 413 when actual byte payload exceeds 10 MB."""
        oversized_bytes = b"0" * (10 * 1024 * 1024 + 1024)  # 10 MB + 1 KB
        files = {"file": ("oversized.png", oversized_bytes, "image/png")}
        response = client.post("/predict", files=files, headers=auth_headers)

        assert response.status_code == 413
        assert "maximum allowed size" in response.json().get("detail", "")

    # --------------------------------------------------------------------------
    # CORS Hardening Tests (Stage 8.2)
    # --------------------------------------------------------------------------

    def test_cors_preflight_allowed_origin(self, client):
        """Test CORS preflight OPTIONS request from allowed origin succeeds with restricted headers."""
        response = client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "X-API-Key, Content-Type",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
        allow_methods = response.headers.get("access-control-allow-methods", "")
        for method in ["GET", "POST", "OPTIONS"]:
            assert method in allow_methods
        allow_headers = response.headers.get("access-control-allow-headers", "")
        assert "X-API-Key" in allow_headers
        assert "Content-Type" in allow_headers

    def test_cors_preflight_disallowed_origin(self, client):
        """Test CORS preflight OPTIONS request from unauthorized origin is rejected."""
        response = client.options(
            "/predict",
            headers={
                "Origin": "http://malicious-external-site.org",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "X-API-Key",
            },
        )
        assert response.status_code == 400 or response.headers.get("access-control-allow-origin") is None
