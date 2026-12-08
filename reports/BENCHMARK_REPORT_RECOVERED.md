# NeuroScan AI: Recovered Checkpoint Hardware Benchmarking Report ⚡🔬

**Date**: 2026-11-28 17:23:34 UTC
**Project**: NeuroScan AI
**Status**: Benchmarking Successfully Completed on Recovered Epoch 14 Checkpoint

---

## 1. Executive Summary
This report presents reproducible hardware benchmarking of **NeuroScan AI** on an **NVIDIA GeForce RTX 3050 Laptop GPU** with PyTorch **2.5.1+cu121** and CUDA **12.1**.
All benchmarks were performed with a batch size of 1 using the official recovered checkpoint (`checkpoints\best_model.pth`, Epoch 14, Validation Macro F1 = `0.963046`) and an actual validation sample (`data/processed/images/10.npy`, Patient `101016`).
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
- **Model Prediction**: **Meningioma** (98.46% confidence)
- **Softmax Probabilities**:
  - Meningioma: `0.9846`
  - Glioma: `0.0149`
  - Pituitary: `0.0004`

---

## 4. Latency Breakdown (milliseconds)

| Pipeline Component | Iterations | Mean ($ms$) | Median ($ms$) | p95 ($ms$) | Std ($ms$) | Min / Max ($ms$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Preprocessing (ImageService)** | 50 | **7.155** | 6.915 | 8.331 | 0.741 | 5.916 / 9.784 |
| **Prediction Forward Pass (GPU)** | 50 | **11.12** | 9.971 | 16.89 | 3.045 | 7.39 / 23.435 |
| **Grad-CAM Backprop & Weights** | 50 | **100.808** | 95.725 | 120.541 | 15.668 | 86.687 / 189.03 |
| **Grad-CAM Float32 Overlay** | 50 | **8.232** | 7.976 | 9.778 | 0.773 | 7.356 / 10.864 |
| **Grad-CAM Total** | 50 | **109.04** | 103.946 | 128.417 | 15.82 | 94.374 / 196.588 |
| **Total In-Memory Pipeline** | 50 | **138.236** | **136.693** | **149.092** | 15.088 | 121.361 / 230.859 |

*Note: Model loading time (1267.3 ms) is a one-time startup cost and is excluded from steady-state inference metrics.*

---

## 5. CUDA Memory Profile
- **Steady-State Allocated**: 407.94 MB
- **Steady-State Reserved**: 516.0 MB
- **Peak Allocated Memory**: **501.34 MB**
- **Peak Reserved Memory**: **516.0 MB** (12.6% of total 4GB VRAM)

---

## 6. Post-Benchmark Checkpoint Invariance Verification
- **Checkpoint Path**: `checkpoints/best_model.pth`
- **Size Before Benchmark**: `214,173,790 bytes` (`204.25 MB`)
- **Size After Benchmark**: `214,173,790 bytes` (`204.25 MB`)
- **Modification Timestamp Before**: `1795885291.9577155`
- **Modification Timestamp After**: `1795885291.9577155`
- **Integrity Status**: **100% UNCHANGED (Zero Byte Delta)**

---

## 7. Conclusions & Engineering Implications
1. **High Performance**: Pure forward inference takes ~11.12 ms, and the complete end-to-end preprocessing, classification, and Grad-CAM visualization pipeline executes in ~138.236 ms mean latency.
2. **Extremely Low VRAM Footprint**: Peak VRAM usage is ~516.0 MB, consuming only ~12.6% of the RTX 3050's 4GB VRAM.
3. **Reproducibility & Safety**: The benchmark ran strictly on the recovered Epoch 14 checkpoint with zero modifications, fully satisfying all Stage 7.2 requirements.
