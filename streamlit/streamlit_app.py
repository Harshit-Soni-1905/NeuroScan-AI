"""
NeuroScan AI - Streamlit Interface
Educational research prototype for brain tumor MRI classification with Grad-CAM explainability.

Reuses the existing ML pipeline directly:
- backend.app.services.model_service.ModelService  (model loading, prediction, Grad-CAM)
- backend.app.services.image_service.ImageService  (image preprocessing)

No modifications are made to the existing FastAPI backend, React frontend, or model code.
"""

import os
import shutil
import sys
import tempfile
import base64
import io
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Force CPU execution before importing any torch-dependent modules.
# Streamlit Community Cloud is CPU-only; this prevents torch from
# attempting to initialize a CUDA device.
# ---------------------------------------------------------------------------
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# ---------------------------------------------------------------------------
# Add project root to sys.path so that `backend` and `src` packages
# resolve correctly regardless of the working directory.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import numpy as np
from PIL import Image

from backend.app.services.model_service import ModelService
from backend.app.services.image_service import ImageService
from backend.app.config import settings

# ---------------------------------------------------------------------------
# Page configuration (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NeuroScan AI — Brain Tumor Classification & Grad-CAM",
    page_icon="🧠",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Hugging Face checkpoint download (public, no token required)
# ---------------------------------------------------------------------------
HF_REPO_ID = "HarshitSoni1905/NeuroScan-AI-Model"
HF_FILENAME = "best_model.pth"
EXPECTED_SIZE_BYTES = 214_173_790


@st.cache_resource
def download_checkpoint_if_needed() -> tuple[bool, str | None]:
    """Download the model checkpoint from Hugging Face if missing locally.

    Uses an atomic copy with a unique temporary file: download to HF cache,
    verify size, copy into a unique temp file in the same directory as the
    final checkpoint (same filesystem), then os.replace() to move it into
    place. Never leaves a partially copied checkpoint behind. An existing
    valid checkpoint is never overwritten unless the replacement passes
    verification.

    Returns:
        (success, error_message)
    """
    ckpt_path = Path(settings.CHECKPOINT_PATH)

    # 1. Check if checkpoint already exists locally with plausible size.
    #    Never touch an existing valid checkpoint.
    if ckpt_path.exists():
        size = ckpt_path.stat().st_size
        if size > 0:
            return True, None

    # 2. Create checkpoints directory if missing
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    # 3. Download from public Hugging Face repository
    try:
        from huggingface_hub import hf_hub_download

        downloaded_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_FILENAME,
            repo_type="model",
        )

        # 4. Verify downloaded file size before copying into place
        downloaded_size = Path(downloaded_path).stat().st_size
        if downloaded_size != EXPECTED_SIZE_BYTES:
            return (
                False,
                f"Downloaded checkpoint size mismatch: expected "
                f"{EXPECTED_SIZE_BYTES:,} bytes, got {downloaded_size:,} bytes.",
            )

        # 5. Atomic copy via unique temp file in the same directory
        temp_path: Path | None = None
        try:
            # Create a unique temp file in the same directory (same filesystem)
            fd, temp_name = tempfile.mkstemp(
                dir=str(ckpt_path.parent),
                prefix=f".{ckpt_path.name}.",
                suffix=".tmp",
            )
            temp_path = Path(temp_name)
            os.close(fd)

            shutil.copy2(downloaded_path, temp_path)

            # Verify the temp copy has the exact expected size
            temp_size = temp_path.stat().st_size
            if temp_size != EXPECTED_SIZE_BYTES:
                return (
                    False,
                    f"Temporary checkpoint size mismatch: expected "
                    f"{EXPECTED_SIZE_BYTES:,} bytes, got {temp_size:,} bytes.",
                )

            # Atomic move into place (same filesystem, atomic on POSIX/Windows)
            os.replace(temp_path, ckpt_path)
            temp_path = None  # Successfully moved; nothing to clean up
        finally:
            # Clean up any partial temp file that still exists
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)

        return True, None

    except ImportError:
        return (
            False,
            "huggingface_hub is not installed. Cannot download checkpoint.",
        )
    except Exception as exc:  # noqa: BLE001 — surface download failures to user
        return False, f"Failed to download checkpoint from Hugging Face: {exc}"


# ---------------------------------------------------------------------------
# Download checkpoint before initializing ModelService
# ---------------------------------------------------------------------------
download_ok, download_error = download_checkpoint_if_needed()

if not download_ok:
    st.error(
        "Model checkpoint could not be obtained. "
        "Please ensure `checkpoints/best_model.pth` exists or can be downloaded."
    )
    st.info(f"Detail: {download_error}")
    st.info(
        "Checkpoint repository: https://huggingface.co/HarshitSoni1905/NeuroScan-AI-Model"
    )
    st.stop()

# ---------------------------------------------------------------------------
# Educational disclaimer (prominent, visible)
# ---------------------------------------------------------------------------
st.error(
    "⚠️ **NeuroScan AI is an educational research prototype, not a medical diagnostic tool. "
    "Predictions and Grad-CAM visualizations must not be used for clinical decisions.**"
)

# ---------------------------------------------------------------------------
# Model loading (cached — runs only once per Streamlit session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model_service():
    """Instantiate ModelService and load the trained checkpoint.

    Returns:
        (ModelService or None, error_message or None)
    """
    service = ModelService()
    try:
        service.load_model()
        return service, None
    except FileNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001 — surface any load failure to the user
        return None, str(exc)


model_service, load_error = load_model_service()

if load_error:
    st.error(
        "Model checkpoint not found or failed to load. "
        "Please ensure `checkpoints/best_model.pth` exists in the project directory."
    )
    st.info(f"Detail: {load_error}")
    st.stop()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🧠 NeuroScan AI — Brain Tumor Classification & Grad-CAM")
st.markdown(
    "Educational research prototype classifying 2D axial T1-weighted contrast-enhanced "
    "MRI slices into **Meningioma**, **Glioma**, or **Pituitary** tumor categories "
    "using a fine-tuned ResNet50 with Grad-CAM explainability."
)

# ---------------------------------------------------------------------------
# File uploader
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload a brain MRI scan",
    type=["png", "jpg", "jpeg"],
    help="Upload a 2D axial T1-weighted contrast-enhanced brain MRI slice (PNG, JPG, or JPEG, max 10 MB).",
)

if uploaded_file is None:
    st.info("Upload an MRI scan to begin classification and Grad-CAM visualization.")
    st.stop()

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
file_bytes = uploaded_file.read()

try:
    transformed_tensor, original_img_norm = ImageService.validate_and_preprocess(
        file_bytes=file_bytes,
        filename=uploaded_file.name,
    )
except ValueError as exc:
    st.error(f"Image preprocessing error: {exc}")
    st.stop()
except Exception as exc:  # noqa: BLE001
    st.error(f"Unexpected preprocessing error: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Inference + Grad-CAM (timed for latency display)
# ---------------------------------------------------------------------------
start_time = time.perf_counter()

try:
    (
        pred_index,
        pred_class_name,
        confidence,
        prob_dict,
        heatmap_base64,
        overlay_base64,
        target_class_name,
    ) = model_service.explain(
        input_tensor=transformed_tensor,
        original_img_norm=original_img_norm,
    )
except Exception as exc:  # noqa: BLE001
    st.error(f"Inference error: {exc}")
    st.stop()

elapsed_ms = (time.perf_counter() - start_time) * 1000.0

# ---------------------------------------------------------------------------
# Results layout
# ---------------------------------------------------------------------------
col_left, col_right = st.columns([1, 1], gap="large")

# --- Left column: original MRI + Grad-CAM visualizations ---
with col_left:
    st.subheader("📷 Original MRI")
    # original_img_norm is a 2D float32 array in [0.0, 1.0] (grayscale)
    st.image(
        original_img_norm,
        caption="Original grayscale MRI slice",
        clamp=True,
        use_container_width=True,
    )

    st.divider()

    st.subheader("🔥 Grad-CAM Heatmap")
    heatmap_bytes = base64.b64decode(heatmap_base64)
    heatmap_image = Image.open(io.BytesIO(heatmap_bytes))
    st.image(
        heatmap_image,
        caption=f"Grad-CAM activation heatmap — target: {target_class_name}",
        use_container_width=True,
    )

    st.subheader("🎨 Grad-CAM Blended Overlay")
    overlay_bytes = base64.b64decode(overlay_base64)
    overlay_image = Image.open(io.BytesIO(overlay_bytes))
    st.image(
        overlay_image,
        caption=f"Float32 blended overlay (α = {settings.GRADCAM_ALPHA})",
        use_container_width=True,
    )

# --- Right column: prediction metrics ---
with col_right:
    st.subheader("📊 Prediction Result")

    st.metric("Predicted Tumor Class", pred_class_name)
    st.metric("Confidence", f"{confidence * 100:.2f}%")
    st.metric("Prediction Latency", f"{elapsed_ms:.1f} ms")

    st.divider()

    st.subheader("📈 Class Probability Distribution")
    for class_name in settings.CLASS_NAMES:
        prob = float(prob_dict.get(class_name, 0.0))
        st.progress(prob, text=f"{class_name}: {prob * 100:.2f}%")

    st.divider()

    st.caption(
        f"Model: {settings.MODEL_NAME}  •  "
        f"Device: {model_service.device}  •  "
        f"Target layer: {settings.TARGET_LAYER_NAME}"
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "NeuroScan AI — Educational Research Prototype. "
    "Built with PyTorch, FastAPI, React, and Streamlit. "
    "Not for clinical use."
)