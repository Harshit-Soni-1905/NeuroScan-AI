# NeuroScan AI — Reproducibility & Deterministic Execution Guide 🧠🔬

## 1. Overview & Architectural Philosophy

Reproducibility is a fundamental engineering requirement for clinical and medical imaging AI systems. Stochastic fluctuations during deep learning workflows can stem from multiple non-deterministic sources: unseeded pseudorandom number generators (PRNGs), non-deterministic GPU kernel selection, asynchronous multi-process data loader worker pools, and floating-point non-associativity across parallel CUDA threads.

NeuroScan AI introduces a centralized, modular reproducibility architecture (**Stage 8.3**) designed to:
1. **Synchronize Random Number Generators**: Coordinated global seeding across Python standard library, NumPy, PyTorch CPU, and PyTorch CUDA.
2. **Enforce Deterministic GPU Execution**: Enforce deterministic cuDNN convolutions, disable dynamic benchmarking heuristics, configure cuBLAS workspaces, and activate PyTorch deterministic algorithm modes.
3. **Isolate Worker Subprocess RNGs**: Seed multi-threaded PyTorch DataLoader worker subprocesses individually via `seed_worker` and dedicated `torch.Generator()` instances.
4. **Cryptographically Track Dataset Provenance**: Verify dataset splits and integrity via manifest SHA-256 digests.
5. **Serialize Full Environment Metadata**: Capture hardware, OS, library versions, and determinism parameters in training checkpoints and evaluation reports.

---

## 2. Centralized Reproducibility Module (`src/utils/reproducibility.py`)

All determinism controls and environment provenance utilities are centralized in `src.utils.reproducibility`.

### 2.1 Setting Global Seeds (`set_global_seed`)

```python
from src.utils.reproducibility import set_global_seed

# Enforce deterministic execution across all modules (Default: seed=42)
set_global_seed(seed=42, deterministic=True, warn_only=False)
```

The `set_global_seed()` function coordinates five critical subsystems:
- **Python Hash Seed**: Sets `os.environ["PYTHONHASHSEED"] = str(seed)` to guarantee consistent dictionary iteration and string hashing.
- **Python Standard Library PRNG**: Calls `random.seed(seed)`.
- **NumPy PRNG**: Calls `np.random.seed(seed)`.
- **PyTorch CPU Generator**: Calls `torch.manual_seed(seed)`.
- **PyTorch CUDA Generators**: Calls `torch.cuda.manual_seed(seed)` and `torch.cuda.manual_seed_all(seed)` across all available GPU devices.

---

## 3. CUDA & cuDNN Determinism Controls

Modern NVIDIA GPUs and deep learning libraries employ multi-threaded optimization algorithms that are non-deterministic by default to maximize throughput. NeuroScan AI implements the following controls:

### 3.1 cuDNN Convolution Algorithms
- **Deterministic Kernels**: `torch.backends.cudnn.deterministic = True` forces cuDNN to use only reproducible convolution algorithms.
- **Disable Heuristic Benchmarking**: `torch.backends.cudnn.benchmark = False` disables cuDNN's runtime algorithm profiling, which can select different kernels between epochs depending on GPU system load and temperature.

### 3.2 cuBLAS Workspace Configuration
On CUDA 10.2 and later, deterministic GEMM (General Matrix Multiply) operations require a pre-allocated workspace.
- **Workspace Config**: Sets `os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"` prior to algorithm execution.
- **Timing Constraint**: The cuBLAS library reads this variable only upon initial cuBLAS context creation. If CUDA operations are invoked before this variable is set, cuBLAS will not allocate the required deterministic workspace and may raise runtime exceptions under `torch.use_deterministic_algorithms(True)`.

### 3.3 PyTorch Deterministic Algorithms
- **Enforcement**: Calls `torch.use_deterministic_algorithms(True, warn_only=warn_only)`.
- **Warning Mode (`warn_only`)**: Certain CUDA kernels (such as atomic operations or specific interpolation routines) lack deterministic implementations on specific GPU architectures. Setting `warn_only=True` logs warnings rather than halting execution with a `RuntimeError`.

---

## 4. Pre-Launch Environment Configuration (Shell Setup)

While `set_global_seed()` dynamically sets environment variables in `os.environ`, certain low-level system behaviors are locked at OS process initialization. For strict, unconditional bitwise determinism across environments, configuring these variables prior to process launch is the recommended standard.

### 4.1 Limitations of In-Process Environment Setting
1. **Python Hash Randomization (`PYTHONHASHSEED`)**:
   - CPython initializes string hash randomization (`_Py_HashRandomization_Init`) during interpreter startup before executing the first line of Python code.
   - Modifying `os.environ["PYTHONHASHSEED"] = str(seed)` inside a running Python script updates the environment table for child subprocesses (e.g., DataLoader workers), but **does not alter the parent process's internal hash seed** retroactively. For deterministic dictionary key iteration and set ordering in the parent interpreter, `PYTHONHASHSEED` must be present in the shell environment before invoking `python`.
2. **CUDA Context Initialization (`CUBLAS_WORKSPACE_CONFIG`)**:
   - The cuBLAS library reads `CUBLAS_WORKSPACE_CONFIG` when the CUDA driver context or first cuBLAS handle is instantiated.
   - If an imported package (or diagnostic probe like `torch.cuda.is_available()`) triggers CUDA context initialization prior to setting `os.environ`, in-process changes will be ignored by the cuBLAS driver. Setting the variable pre-launch guarantees correct workspace allocation regardless of import sequencing.

### 4.2 Shell Pre-Launch Commands

#### PowerShell (Windows 11 / Windows Server)
```powershell
# Set deterministic environment variables in current PowerShell session
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:PYTHONHASHSEED = "42"

# Launch training, evaluation, or test suites
python scripts/run_recovery_training.py
```

To persist these across PowerShell sessions:
```powershell
[System.Environment]::SetEnvironmentVariable('CUBLAS_WORKSPACE_CONFIG', ':4096:8', [System.EnvironmentVariableTarget]::User)
[System.Environment]::SetEnvironmentVariable('PYTHONHASHSEED', '42', [System.EnvironmentVariableTarget]::User)
```

#### Bash / POSIX Shell (Linux / macOS / WSL)
```bash
# Export deterministic environment variables
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTHONHASHSEED="42"

# Launch training, evaluation, or test suites
python scripts/run_recovery_training.py
```

---

## 5. Training Pipeline Integration & Architectural Rationale

### 5.1 Recovery Training Entry Point (`scripts/run_recovery_training.py`)
Deterministic execution is initiated at the earliest stage of the recovery training runner:
```python
# Centralized PRNG and deterministic execution synchronization
# Invoked prior to model initialization, DataLoader creation, and CUDA tensor allocation
set_global_seed(seed=config["random_seed"], deterministic=True)

# DataLoaders instantiated with explicit seed (held-out test split safely ignored)
train_loader, val_loader, _ = create_dataloaders(
    batch_size=config["batch_size"],
    num_workers=2,
    pin_memory=(device == "cuda"),
    seed=config["random_seed"]
)
```

### 5.2 Architectural Rationale: Unmodified `src/training/trainer.py`
The core training engine in `src/training/trainer.py` is deliberately kept free of hardcoded `set_global_seed()` calls:
1. **Separation of Concerns**: `trainer.py` is a computation engine responsible for forward passes, loss calculation, backward propagation, optimizer stepping, and metric collection. Environment setup and PRNG initialization belong exclusively to entry points and orchestration scripts.
2. **Epoch Shuffling Invariance**: Re-seeding inside `trainer.py` or between epoch loops would reset the PRNG state, causing identical data batches and identical augmentation transforms across epochs. PRNG initialization at the entry point allows PyTorch's `DataLoader` and `torch.Generator` to advance naturally epoch-by-epoch while maintaining full run-to-run reproducibility.
3. **Composability**: Keeping `trainer.py` unopinionated allows callers (hyperparameter searches, recovery runs, unit tests) to specify their own seeding regimes without collision.

---

## 4. DataLoader Reproducibility & Worker Isolation

In PyTorch, asynchronous data loading with `num_workers > 0` spawns independent worker subprocesses. Each worker process initializes an independent PRNG state. If unmanaged, workers can produce divergent augmentation sequences and index samplings.

### 4.1 Dedicated Generator Initialization
In `src/data/dataloader.py`:
```python
generator = torch.Generator()
generator.manual_seed(seed)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=pin_memory,
    persistent_workers=True if num_workers > 0 else False,
    generator=generator,
    worker_init_fn=seed_worker,
)
```

### 4.2 Worker Initialization Function (`seed_worker`)
The `seed_worker` function extracts the unique 64-bit seed assigned by PyTorch to each worker subprocess and initializes NumPy and Python random generators:
```python
def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
```

---

## 5. Dataset Provenance & Manifest Cryptographic Hashing

The complete dataset contains 3,064 pre-extracted 2D axial T1-weighted contrast-enhanced brain MRI images from 233 patients, partitioned into training, validation, and held-out test sets using patient-level separation. The dataset consists exclusively of pre-extracted 2D axial slices; no coronal or sagittal images are present or used.

To guarantee that model training and evaluations are cryptographically tied to exact data splits, `compute_manifest_hash()` generates a SHA-256 digest of `data/processed/manifest.csv`.

```python
from src.utils.reproducibility import compute_manifest_hash

manifest_hash = compute_manifest_hash("data/processed/manifest.csv")
print(f"Dataset Manifest SHA-256: {manifest_hash}")
```

This prevents undetected silent data drift, label corruption, or split modifications across experiments.

### Test Split Isolation & Metadata Inspection Distinction
There is a fundamental engineering distinction between:
1. **Inspecting Split Metadata**: Reading partition metadata (`splits.json`, `manifest.csv`) during automated tests (such as `test_patient_level_split_zero_leakage` and `test_compute_manifest_hash_validity`) to mathematically and cryptographically prove zero patient overlap between train, validation, and test splits.
2. **Model Inference / Evaluation**: Executing forward passes or calculating classification loss and metrics on held-out test image tensors.

Automated unit tests inspect test split metadata to verify partitioning integrity, but held-out test image tensors are never loaded for model inference or evaluation during standard development, recovery runs, or audits. Zero held-out test image inference or evaluation was performed during Stage 8.5.

---

## 6. Metadata Tracking in Checkpoints & Evaluations

### 6.1 Checkpoint Serialization (`src/training/checkpoint.py`)
Every checkpoint saved via `save_checkpoint()` automatically embeds a complete `reproducibility_metadata` dictionary:
```json
{
  "epoch": 14,
  "train_loss": 0.0812,
  "val_loss": 0.1018,
  "val_acc": 0.9680,
  "val_f1": 0.9630,
  "reproducibility_metadata": {
    "random_seed": 42,
    "deterministic_mode": true,
    "deterministic_algorithms_enabled": true,
    "cudnn_deterministic": true,
    "cudnn_benchmark": false,
    "cublas_workspace_config": ":4096:8",
    "pytorch_version": "2.6.0+cu126",
    "torchvision_version": "0.21.0+cu126",
    "python_version": "3.11.9",
    "platform": "win32",
    "cuda_available": true,
    "cuda_version": "12.6",
    "cudnn_version": 90500,
    "gpu_model": "NVIDIA GeForce RTX 3050 Laptop GPU",
    "gpu_count": 1,
    "manifest_sha256": "4b68eefad43111f153a8080fcfbb7e1136bfe611ec5ae31bf9bbd414a921d7b1"
  }
}
```

### 6.2 Evaluation Provenance (`src/evaluation/evaluate_test.py`)
During test evaluation, `metrics_json` records the exact execution environment, enabling full retrospective audits of model classification performance.

---

## 7. Automated Test Suite (`tests/test_reproducibility.py`)

A comprehensive 8-point unit and integration test suite verifies deterministic controls:
1. `test_set_global_seed_consistency`: Asserts identical PRNG output across repeated runs for Python, NumPy, and PyTorch CPU.
2. `test_cuda_seed_consistency`: Asserts identical tensor generation on CUDA hardware.
3. `test_cudnn_determinism_flags`: Validates that `deterministic=True` and `benchmark=False` flags toggle correctly.
4. `test_dataloader_batch_sequence_identity`: Confirms identical batch ordering and image tensors across DataLoaders with identical seeds.
5. `test_dataloader_different_seeds_produce_different_sequences`: Confirms that distinct seeds produce distinct sample sequences.
6. `test_seed_worker_execution`: Validates worker initialization seeding.
7. `test_get_reproducibility_metadata_structure`: Validates all 16 provenance dictionary fields and types.
8. `test_compute_manifest_hash_validity`: Validates 64-character SHA-256 manifest digest.

Execute the suite:
```bash
python -m pytest tests/test_reproducibility.py -v
```

---

## 8. Summary of Compliance & Safety Invariance

- **Checkpoints Invariance**: Model weight files (`checkpoints/best_model.pth` and `checkpoints/latest_checkpoint.pth`) remain bitwise invariant with verified SHA-256 hashes.
- **Zero Retraining**: All changes are structural engineering controls and utilities; no weights were updated.
- **Zero Test Inference**: Evaluation split remained untouched; no new inference passes were run against held-out data.
