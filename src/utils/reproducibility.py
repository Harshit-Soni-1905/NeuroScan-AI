"""
NeuroScan AI - Centralized Reproducibility and Deterministic Execution Utility
Provides centralized random seeding, deterministic cuDNN and PyTorch configuration,
DataLoader worker seeding, and experiment environment metadata capture.

Stage 8.3: Reproducibility & Deterministic Execution
"""

import hashlib
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

try:
    import torchvision
    TORCHVISION_VERSION = torchvision.__version__
except ImportError:
    TORCHVISION_VERSION = None

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_MANIFEST_PATH = BASE_DIR / "data" / "processed" / "manifest.csv"


def set_global_seed(
    seed: int = 42,
    deterministic: bool = True,
    warn_only: bool = False,
) -> None:
    """
    Sets global random seeds across Python, NumPy, PyTorch CPU, and all CUDA devices.
    Configures cuDNN and PyTorch deterministic execution modes.

    Args:
        seed: Integer seed value (default: 42).
        deterministic: Whether to enforce deterministic algorithms and cuDNN settings.
        warn_only: If True, PyTorch will warn instead of raising RuntimeError when an
            operation lacks a deterministic implementation (supported in PyTorch >= 1.11).

    Runtime Notes:
        - When deterministic=True, CUBLAS_WORKSPACE_CONFIG is set to ':4096:8' if not
          already set, which is required by CUDA/cuBLAS for deterministic GEMM operations.
        - Certain PyTorch operations (such as certain convolutions, upsampling methods,
          or atomic operations in CUDA) do not have deterministic implementations.
          If warn_only=False, those operations will raise a RuntimeError.
        - Does not initialize CUDA context unless CUDA is already available.
    """
    # 1. Python standard library random & hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    # 2. NumPy random seed
    np.random.seed(seed)

    # 3. PyTorch CPU seed
    torch.manual_seed(seed)

    # 4. PyTorch CUDA seeds (all available GPUs)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # 5. Deterministic cuDNN and algorithm settings
    if deterministic:
        # cuBLAS workspace config required for deterministic algorithms on CUDA >= 10.2
        if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # Enforce deterministic PyTorch algorithms
        try:
            torch.use_deterministic_algorithms(True, warn_only=warn_only)
        except TypeError:
            # Fallback for older PyTorch versions that do not support warn_only kwarg
            torch.use_deterministic_algorithms(True)
        except Exception as e:
            logger.warning(
                f"Could not enable torch.use_deterministic_algorithms: {e}. "
                "Deterministic execution may not be fully guaranteed."
            )
            raise
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass

    logger.info(
        f"Global seed set to {seed} (deterministic={deterministic}, warn_only={warn_only})."
    )


def seed_worker(worker_id: int) -> None:
    """
    DataLoader worker initialization function (worker_init_fn).
    Ensures that each PyTorch worker process seeds its Python random and NumPy RNGs
    deterministically using the initial seed assigned to the worker by PyTorch.

    Args:
        worker_id: The ID of the worker process (0 to num_workers - 1).
    """
    # torch.initial_seed() returns a unique 64-bit integer per worker
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def compute_manifest_hash(manifest_path: Optional[Path] = None) -> Optional[str]:
    """
    Computes the SHA-256 checksum of the dataset manifest file for experiment provenance.

    Args:
        manifest_path: Path to manifest.csv. If None, uses default processed manifest.

    Returns:
        Hex-encoded SHA-256 string, or None if the manifest does not exist.
    """
    target_path = Path(manifest_path) if manifest_path else DEFAULT_MANIFEST_PATH
    if not target_path.exists():
        return None

    sha256 = hashlib.sha256()
    with open(target_path, "rb") as f:
        while chunk := f.read(64 * 1024):
            sha256.update(chunk)
    return sha256.hexdigest()


def get_reproducibility_metadata(
    seed: Optional[int] = None,
    deterministic: Optional[bool] = None,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Captures complete environment and configuration metadata for reproducibility tracking
    during training and evaluation runs.

    Args:
        seed: Random seed used in the experiment.
        deterministic: Whether deterministic execution was requested.
        manifest_path: Optional custom path to dataset manifest.

    Returns:
        Dictionary containing software versions, hardware specs, seeding, and determinism settings.
    """
    cuda_avail = torch.cuda.is_available()
    deterministic_algo_enabled = False
    try:
        deterministic_algo_enabled = torch.are_deterministic_algorithms_enabled()
    except Exception:
        pass

    metadata: Dict[str, Any] = {
        "random_seed": seed,
        "deterministic_mode": deterministic,
        "deterministic_algorithms_enabled": deterministic_algo_enabled,
        "cudnn_deterministic": getattr(torch.backends.cudnn, "deterministic", False),
        "cudnn_benchmark": getattr(torch.backends.cudnn, "benchmark", True),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "pytorch_version": torch.__version__,
        "torchvision_version": TORCHVISION_VERSION,
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda if cuda_avail else None,
        "cudnn_version": torch.backends.cudnn.version() if cuda_avail else None,
        "gpu_model": torch.cuda.get_device_name(0) if cuda_avail else None,
        "gpu_count": torch.cuda.device_count() if cuda_avail else 0,
        "manifest_sha256": compute_manifest_hash(manifest_path),
    }

    return metadata
