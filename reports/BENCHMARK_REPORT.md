# NeuroScan AI: Hardware Benchmarking Report ⚡🔬

## 1. Executive Summary
This report presents reproducible hardware benchmarking of **NeuroScan AI** on an **NVIDIA GeForce RTX 3050 Laptop GPU** with **2.5.1+cu121** and CUDA **12.1**.
All benchmarks were performed with a batch size of 1 using the official checkpoint (`checkpoints\best_model.pth`, Epoch 1) and an actual validation sample (`data/processed/images/10.npy`, Patient `101016`).
The held-out test split was **never** accessed.

---

## 2. Hardware & Environment Specifications
- **GPU Device**: NVIDIA GeForce RTX 3050 Laptop GPU
- **VRAM Capacity**: 4095.5 MB (4.0 GB)
- **PyTorch Version**: 2.5.1+cu121
- **CUDA Runtime**: 12.1
- **Batch Size**: 1 (Single image inference)
- **Synchronization**: `torch.cuda.synchronize()` enforced around all GPU timer markers.

---

## 3. Validation Sample & Prediction
- **Sample File**: `data/processed/images/10.npy` (`docs\integration_samples\validation_meningioma.png`)
- **Patient ID**: `101016` (strictly within `val` split; 0% patient leakage)
- **Ground Truth**: Meningioma
- **Model Prediction**: **Pituitary** (100.00% confidence)
- **Softmax Probabilities**:
  - Meningioma: `0.0000`
  - Glioma: `0.0000`
  - Pituitary: `1.0000`

---

## 4. Latency Breakdown (milliseconds)

| Pipeline Component | Iterations | Mean ($ms$) | Median ($ms$) | p95 ($ms$) | Std ($ms$) | Min / Max ($ms$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Preprocessing (ImageService)** | 30 | **4.835** | 4.519 | 6.623 | 1.008 | 3.735 / 7.738 |
| **Prediction Forward Pass (GPU)** | 50 | **6.198** | 5.484 | 9.539 | 1.579 | 4.448 / 11.158 |
| **Grad-CAM Backprop & Weights** | 30 | **93.03** | 76.679 | 151.362 | 30.584 | 64.009 / 161.442 |
| **Grad-CAM Float32 Overlay** | 30 | **9.031** | 8.518 | 11.605 | 1.314 | 7.625 / 12.855 |
| **Grad-CAM Total** | 30 | **102.06** | 85.585 | 160.739 | 30.362 | 71.888 / 169.309 |
| **Total In-Memory Pipeline** | 30 | **116.574** | **114.685** | **131.26** | 9.371 | 99.458 / 147.738 |

*Note: Model loading time (1005.04 ms) is a one-time startup cost and is excluded from steady-state inference metrics.*

---

## 5. CUDA Memory Profile
- **Steady-State Allocated**: 294.21 MB
- **Steady-State Reserved**: 416.0 MB
- **Peak Allocated Memory**: **387.33 MB**
- **Peak Reserved Memory**: **416.0 MB** (10.16% of total 4GB VRAM)

---

## 6. Conclusions & Engineering Implications
1. **Low Latency**: The forward pass executes in ~6 ms, and complete end-to-end preprocessing, classification, and Grad-CAM visual explanation completes in ~117 ms.
2. **Minimal VRAM Footprint**: Peak memory consumption is under 416 MB, consuming less than 15% of the RTX 3050's 4GB VRAM.
3. **Clinical Non-Diagnostic Scope**: NeuroScan AI operates as a responsive research prototype and demonstration platform, designed for educational exploration of deep neural network interpretability.
