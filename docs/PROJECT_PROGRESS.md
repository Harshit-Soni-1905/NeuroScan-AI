# NeuroScan AI: Project Progress Tracker 📊🧠

## Overview
NeuroScan AI is an end-to-end deep learning system for brain MRI tumor classification (Meningioma, Glioma, Pituitary) and Grad-CAM explainability, featuring a FastAPI backend and a React + Tailwind CSS clinical dashboard.

---

## Stage Completion Status

### ✅ Stage 1: Dataset Engineering & Exploration
- Parsed 3,064 Figshare `.mat` brain MRI slices across 233 unique patients.
- Enforced patient-aware splitting (no patient overlap between train, val, and test).
- Generated dataset distribution and exploratory analysis reports.

### ✅ Stage 2: Model Architecture & Training
- Built PyTorch ResNet-50 classifier with mixed precision training (`torch.cuda.amp`) optimized for NVIDIA RTX 3050 (4 GB VRAM).
- Checkpoint `checkpoints/best_model.pth` achieved **96.30% validation macro F1** (Epoch 14).
- Checkpoint invariance actively tracked and verified.

### ✅ Stage 3: Explainable AI (Grad-CAM)
- Implemented Grad-CAM hooked into `model.model.layer4[-1]`.
- Generates JET color heatmaps and float32 blended overlays to visualize convolutional activations.

### ✅ Stage 4: FastAPI Backend Architecture
- Structured modular service architecture: `ModelService` (singleton with re-entrant `threading.Lock`), `ImageService` (PIL memory-only decoding and ImageNet normalization), and Pydantic schemas.
- Endpoints: `GET /health`, `POST /predict`, `POST /explain`.

### ✅ Stage 5: React Frontend Dashboard
- Developed modern React + Tailwind CSS dashboard with drag-and-drop upload, class probability distributions, and interactive Grad-CAM heatmap inspection.

### ✅ Stage 6: Full-Stack Integration
- Verified end-to-end communication between React frontend and FastAPI backend.

### ✅ Stage 7: Hardware & Latency Benchmarking
- Benchmarked on NVIDIA RTX 3050 Laptop GPU (4 GB VRAM).
- Forward pass inference latency: ~20–30 ms; Grad-CAM generation: ~40–60 ms. Peak VRAM < 1.2 GB.

### ✅ Stage 8.1: Backend API Security Hardening
- **Authentication**: Header-based `X-API-Key` authentication protecting `/predict` and `/explain`.
- **Timing Defense**: Constant-time key comparison via `secrets.compare_digest()`.
- **Fail-Safe Closed**: Defaults to 401 Unauthorized if server key is unconfigured.
- **Client Security**: Clarified that client-side API keys in Vite bundles are internal-prototype-only.
- **Health Endpoint**: `GET /health` remains public for monitoring.
- **Automated Tests**: 17 unit and integration tests passing.

### ✅ Stage 8.2: Rate Limiting & Request Protection
- **Process-Local Rate Limiting (`slowapi`)**:
  - `POST /predict`: Default 10 requests/minute per client IP (`RATE_LIMIT_PREDICT`).
  - `POST /explain`: Default 5 requests/minute per client IP (`RATE_LIMIT_EXPLAIN`).
  - Toggleable via `RATE_LIMIT_ENABLED` (boolean, default true).
  - Custom exception handler returning structured JSON **HTTP 429 Too Many Requests** (`RATE_LIMIT_EXCEEDED`).
  - Process-local in-memory note: Appropriate for single-worker prototype deployments.
- **Upload Size Streaming Protection**:
  - Rejects oversized requests with **HTTP 413 Content Too Large** (10 MB ceiling).
  - Fast-path rejection via `Content-Length` header check.
  - Chunked streaming validation (64 KB buffers) preventing unbounded RAM allocation when headers are missing or spoofed.
  - Rejects empty uploads with HTTP 400 Bad Request and ensures clean descriptor closure in `finally` blocks.
- **CORS Hardening (Least Privilege)**:
  - Restricted strictly to local development origins (`localhost:3000`, `localhost:5173`, `127.0.0.1:3000`, `127.0.0.1:5173`).
  - Allowed methods restricted to `["GET", "POST", "OPTIONS"]` (no wildcards).
  - Allowed headers restricted to `["Content-Type", "X-API-Key"]` (no wildcards).
- **Automated Tests**: 24 automated tests passing (100% pass rate).
- **Cryptographic Checkpoint Invariance**: Exact SHA-256 match confirmed for `best_model.pth` and `latest_checkpoint.pth`.

### ✅ Stage 8.3: Reproducibility & Deterministic Execution
- **Centralized Seeding & Determinism Utility (`src/utils/reproducibility.py`)**:
  - `set_global_seed(seed, deterministic, warn_only)`: Synchronizes PRNG seeds across Python standard library (`random.seed`), process hashing (`PYTHONHASHSEED`), NumPy (`np.random.seed`), PyTorch CPU (`torch.manual_seed`), and PyTorch CUDA (`torch.cuda.manual_seed_all`).
  - cuDNN determinism: Enforces `torch.backends.cudnn.deterministic = True` and disables heuristic profiling `torch.backends.cudnn.benchmark = False`.
  - cuBLAS workspace config: Sets `os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"` for deterministic GEMM on CUDA >= 10.2.
  - PyTorch deterministic algorithms: Calls `torch.use_deterministic_algorithms(True, warn_only=warn_only)`.
  - Worker seeding: `seed_worker(worker_id)` seeds worker-local Python and NumPy PRNGs using `torch.initial_seed() % (2**32)`.
  - Dataset provenance: `compute_manifest_hash()` generates a SHA-256 digest of `manifest.csv`.
  - Metadata capture: `get_reproducibility_metadata()` serializes 16 hardware, software, and determinism fields.
- **Recovery Training Entry Point Seeding (`scripts/run_recovery_training.py`)**:
  - Centralized seeding via `set_global_seed(seed=config["random_seed"], deterministic=True)` placed before model initialization, DataLoader creation, and CUDA tensor allocation.
  - Configured seed explicitly forwarded: `create_dataloaders(..., seed=config["random_seed"])`.
  - Safely ignores test DataLoader (`train_loader, val_loader, _`), guaranteeing zero test split leakage.
  - `src/training/trainer.py` maintained unmodified to preserve clear architectural boundaries and avoid epoch-level PRNG resets.
- **DataLoader Reproducibility (`src/data/dataloader.py`)**:
  - `create_dataloaders()` updated to accept configurable `seed: Optional[int] = 42`.
  - Attaches dedicated `torch.Generator` manual seed and `seed_worker` init function to DataLoaders.
- **Training Checkpoint Metadata (`src/training/checkpoint.py`)**:
  - Checkpoint serialization automatically records full `reproducibility_metadata` dictionary inside checkpoint and `training_config.json`.
- **Evaluation Provenance Logging (`src/evaluation/evaluate_test.py`)**:
  - Evaluation report structure enriched with 16 reproducibility fields (random seed, cuDNN flags, PyTorch version, GPU model, manifest hash).
  - Maintained zero-inference invariant on held-out test split (Safety Rule #5).
- **Automated Test Suite (`tests/test_reproducibility.py`)**:
  - 10 comprehensive unit and integration tests covering global seeding consistency, cuDNN toggles, DataLoader sequence reproducibility, worker seeding, metadata structure, manifest hashing, dynamic mock runner call order, and AST structural sequence inspection.
  - 100% pass rate across entire codebase (36 ML tests + 24 API tests = 60 passing tests).
- **Comprehensive Documentation (`docs/REPRODUCIBILITY_GUIDE.md`)**:
  - Complete engineering guide covering reproducibility philosophy, CUDA determinism caveats, worker isolation, shell pre-launch commands (`$env:CUBLAS_WORKSPACE_CONFIG` and `$env:PYTHONHASHSEED` for PowerShell and Bash), and in-process environment variable timing limitations.
- **Cryptographic Checkpoint Invariance**:
  - Exact SHA-256 match re-verified for `best_model.pth` and `latest_checkpoint.pth`.

### ✅ Stage 8.4: Medical Terminology & Documentation Cleanup
- **Clinical Disclaimer Standardized**:
  - Enforced standardized clinical disclaimer across frontend (`DisclaimerBanner.jsx`), backend config (`backend/app/config.py`), and documentation (`README.md`, `docs/FRONTEND_DASHBOARD.md`, `docs/FASTAPI_BACKEND.md`):
    > *"NeuroScan AI is an educational research prototype for brain MRI tumor classification. It is not a medical device and must not be used for diagnosis, treatment decisions, or clinical care. Predictions and Grad-CAM visualizations are experimental model outputs and may be incorrect. Always consult qualified medical professionals for medical interpretation."*
  - Removed diagnostic overclaims and updated UI terminology from "diagnostic inference" to "model prediction" / "classification prediction".
  - Refined healthcare regulatory and privacy notice: "This educational prototype has not been assessed or designed to demonstrate compliance with HIPAA or other healthcare regulatory and privacy frameworks. It should not be used to process identifiable patient information." Does not claim formal compliance or non-compliance certification.
- **MRI Intensity & Preprocessing Alignment**:
  - Verified zero inappropriate use of CT-specific Hounsfield Units (HU).
  - Documented that MRI pixel intensities are arbitrary, generally unitless signal values influenced by acquisition parameters, scanner characteristics, and reconstruction. Clarified that MRI intensities are not calibrated physical measurements and are not Hounsfield Units.
  - Accurately documented the 4-step preprocessing pipeline across docs and UI:
    1. Load 2D MRI slice.
    2. Apply per-image min-max normalization mapping intensities to $[0.0, 1.0]$.
    3. Replicate 1-channel grayscale to 3 channels.
    4. Apply PyTorch ImageNet standardization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Dataset Scope & Closed-World Limitations**:
  - Documented 3-class closed-world constraint: classifies strictly among Meningioma, Glioma, Pituitary.
  - Explicitly noted that no "healthy/normal" class exists and the model cannot detect non-brain tissue, healthy scans, or out-of-distribution tumor subtypes.
  - Documented dataset provenance: The complete dataset contains 3,064 pre-extracted 2D MRI images from 233 patients (Jun Cheng Figshare cohort), partitioned into training, validation, and held-out test sets using patient-level separation. Splitting prevented data leakage, but the cohort is not representative of broad clinical populations.
- **DICOM / NIfTI Format Ingestion Limitations**:
  - Explicitly documented that backend and frontend support only 2D standard image formats (`PNG`, `JPG`, `JPEG`).
  - Native 3D volumetric DICOM series (`.dcm`) and NIfTI volumes (`.nii`, `.nii.gz`) are not supported.
- **Grad-CAM Interpretability Standardization**:
  - Standardized Grad-CAM documentation across `GradCAMViewer.jsx` and docs:
    - Computes coarse spatial heatmaps from $7 \times 7$ feature maps (`layer4[-1]`) upsampled to $224 \times 224$.
    - Serves as an interpretability aid showing regions that influenced model logits; **not** a tumor boundary or segmentation mask.
    - Visual correlation does not establish anatomical truth or clinical causality.
- **Metric Claim Separation & Experimental Attribution**:
  - Clearly distinguished 96.80% validation accuracy / 96.30% validation Macro F1 (validation split, Epoch 14) from 90.51% historical test accuracy.
  - Clarified that 0.9856 Multiclass ROC-AUC is an area under the curve metric, never termed "accuracy".
  - All metrics characterized as experimental outcomes on the Jun Cheng Figshare dataset.
- **Cryptographic Checkpoint Invariance**:
  - Re-verified SHA-256 integrity for `best_model.pth` and `latest_checkpoint.pth`.

### ✅ Stage 8.5: Final Audit Report Corrections
- **Correction 1: MRI Orientation**:
  - Verified original dataset characteristics: the Figshare cohort consists exclusively of pre-extracted 2D axial T1-weighted contrast-enhanced brain MRI images across 233 patients.
  - Removed unsupported claims that the model was trained across multi-planar (axial, coronal, and sagittal) images.
  - Documented accurate orientation terminology consistently across all documentation.
- **Correction 2: Closed-World Classifier Limitations**:
  - Replaced assertions claiming that unfamiliar images will necessarily produce high-confidence false positives.
  - Clarified five specific closed-world characteristics:
    1. The model has three output classes (Meningioma, Glioma, Pituitary).
    2. It has no normal/healthy class or non-neoplastic control category.
    3. It has no out-of-distribution (OOD) rejection mechanism.
    4. Every accepted image receives one of the three class predictions (softmax probabilities sum to 1.0).
    5. Confidence values are not reliable measures of diagnostic certainty on unfamiliar inputs (such as non-brain images, healthy brain scans, unrepresented pathologies, or scans with non-axial orientation).
- **Correction 3: Test Split Isolation Terminology**:
  - Clarified the fundamental engineering distinction between:
    1. Inspecting split metadata (`splits.json`, `manifest.csv`) during automated tests to mathematically and cryptographically verify patient-level separation.
    2. Performing model inference or evaluation on held-out test images.
  - Reviewed test suite implementations (`test_patient_level_split_zero_leakage`, `test_compute_manifest_hash_validity`, `test_dataloader_batch_sequence_identity`) and documented that tests inspect metadata without loading held-out test image tensors into the model.
  - Confirmed that zero held-out test image inference or evaluation was performed during Stage 8.5.
- **Correction 4: Operational Limitations**:
  - Documented client-side API key exposure: `VITE_NEUROSCAN_API_KEY` is bundled directly into client JavaScript assets at build time by Vite.
  - Clarified that the frontend API key mechanism is suitable strictly for local/internal demonstration prototypes.
  - Documented that the GPU inference lock (`_inference_lock` in `ModelService`) is process-local and synchronizes CUDA calls only within a single process.
  - Noted that multi-worker GPU deployment (`uvicorn --workers > 1`) is unsupported without additional external coordination mechanisms (centralized queues, IPC, Redis).
  - Clarified that the local development server runs over HTTP and does not provide TLS encryption; data in transit is unencrypted.
- **Correction 5: Final Verification & Invariance**:
  - Strictly documentation-only modifications applied; zero application source code, architecture, datasets, model weights, API behavior, or dependencies changed.
  - Zero model training or held-out test evaluation executed.
  - Both production checkpoint SHA-256 hashes verified bitwise invariant.

---

## Model Checkpoint Invariance Log
| Checkpoint | Target Path | SHA-256 Checksum | Status |
|---|---|---|---|
| Best Model | `checkpoints/best_model.pth` | `3205ebed0f53bbcb7b46156367c5ccd1a7a8897e497cd8549fb0fed8030fd792` | Verified Invariant |
| Latest Checkpoint | `checkpoints/latest_checkpoint.pth` | `b081ef5ff02b468a5fd7b52538245c9ded505664831a25957ff8e6a3bd0e73d3` | Verified Invariant |
