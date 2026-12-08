"""
NeuroScan AI - MATLAB .mat File Parser
Safely parses individual MATLAB .mat files from the Jun Cheng Figshare brain tumor dataset.
Supports both MATLAB v7.3 (HDF5-based via h5py) and earlier MATLAB formats (via scipy.io.loadmat).
Extracts: image, label, patient ID (PID), tumor mask, and tumor border.
"""

import numpy as np
import scipy.io
from pathlib import Path

try:
    import h5py
except ImportError:
    h5py = None

class BrainTumorMatParser:
    """Parser for Figshare brain tumor .mat files (supports v7.3 HDF5 & legacy MAT formats)."""

    LABEL_MAPPING = {
        1: "meningioma",
        2: "glioma",
        3: "pituitary"
    }

    @staticmethod
    def parse_file(file_path):
        """
        Parses a single .mat file and extracts cjdata fields.
        Returns a dictionary containing image, label, label_name, patient_id, mask, and border.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"MAT file not found: {path}")

        # Try HDF5 (MATLAB v7.3 format) first
        if h5py is not None:
            try:
                with h5py.File(str(path), "r") as f:
                    if "cjdata" in f:
                        cjdata = f["cjdata"]

                        raw_image = np.array(cjdata["image"], dtype=np.float32)
                        image = raw_image.T if raw_image.ndim == 2 else raw_image

                        raw_label = np.array(cjdata["label"]).squeeze()
                        label = int(raw_label.item()) if raw_label.size == 1 else int(raw_label[0])

                        if "PID" in cjdata:
                            pid_data = np.array(cjdata["PID"])
                            if pid_data.dtype.kind in ('U', 'S'):
                                pid = str(pid_data.item())
                            else:
                                pid = "".join(chr(c) for c in pid_data.flatten() if c != 0)
                        else:
                            pid = "UNKNOWN"

                        if "tumorMask" in cjdata:
                            raw_mask = np.array(cjdata["tumorMask"], dtype=np.uint8)
                            mask = raw_mask.T if raw_mask.ndim == 2 else raw_mask
                        else:
                            mask = np.zeros(image.shape, dtype=np.uint8)

                        if "tumorBorder" in cjdata:
                            border = np.array(cjdata["tumorBorder"]).flatten()
                        else:
                            border = np.array([])

                        label_name = BrainTumorMatParser.LABEL_MAPPING.get(label, "unknown")

                        return {
                            "file_name": path.name,
                            "image": image,
                            "label": label,
                            "label_name": label_name,
                            "patient_id": pid,
                            "mask": mask,
                            "border": border,
                            "height": image.shape[0] if len(image.shape) >= 2 else 0,
                            "width": image.shape[1] if len(image.shape) >= 2 else 0,
                            "min_val": float(image.min()),
                            "max_val": float(image.max()),
                            "mean_val": float(image.mean())
                        }
            except (OSError, KeyError):
                pass

        # Legacy scipy.io.loadmat parser (for synthetic tests or older MAT versions)
        try:
            mat_data = scipy.io.loadmat(str(path), struct_as_record=False, squeeze_me=True)
        except Exception as e:
            raise ValueError(f"Failed to load MAT file {path.name}: {e}")

        if 'cjdata' not in mat_data:
            raise KeyError(f"'cjdata' struct missing in {path.name}")

        cjdata = mat_data['cjdata']
        image = getattr(cjdata, 'image', None)
        label = getattr(cjdata, 'label', None)
        pid = getattr(cjdata, 'PID', None)
        mask = getattr(cjdata, 'tumorMask', None)
        border = getattr(cjdata, 'tumorBorder', None)

        if image is None:
            raise ValueError(f"'image' field missing in {path.name}")
        if label is None:
            raise ValueError(f"'label' field missing in {path.name}")

        image = np.array(image, dtype=np.float32)
        label = int(label)

        if pid is not None:
            if isinstance(pid, np.ndarray):
                pid = str(pid.item()) if pid.size == 1 else str(pid)
            else:
                pid = str(pid)
        else:
            pid = "UNKNOWN"

        label_name = BrainTumorMatParser.LABEL_MAPPING.get(label, "unknown")
        mask = np.array(mask, dtype=np.uint8) if mask is not None else np.zeros(image.shape, dtype=np.uint8)
        border = np.array(border).flatten() if border is not None else np.array([])

        return {
            "file_name": path.name,
            "image": image,
            "label": label,
            "label_name": label_name,
            "patient_id": pid,
            "mask": mask,
            "border": border,
            "height": image.shape[0] if len(image.shape) >= 2 else 0,
            "width": image.shape[1] if len(image.shape) >= 2 else 0,
            "min_val": float(image.min()),
            "max_val": float(image.max()),
            "mean_val": float(image.mean())
        }
