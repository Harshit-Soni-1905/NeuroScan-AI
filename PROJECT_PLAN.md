# PROJECT_PLAN.md — NeuroScan AI

## 1. Project Overview & Educational Objective
**NeuroScan AI** is an end-to-end deep learning web application designed to classify brain MRI scans into three tumor categories (Meningioma, Glioma, Pituitary tumor) using the benchmark Jun Cheng Figshare dataset. Beyond mere classification, NeuroScan AI integrates **Explainable AI (Grad-CAM)** to highlight region-of-interest heatmaps, providing transparency into model predictions.

As an educational project for a Computer Science student, the goal is not just to generate working code, but to master fundamental ML engineering principles: robust data handling, preventing data leakage, transfer learning, efficient GPU utilization (RTX 3050 4GB VRAM), and full-stack integration (FastAPI + React).

---

## 2. Scope & Boundaries
- **In-Scope**:
  - Exploratory Data Analysis & MATLAB (`.mat`) file parsing.
  - Patient-aware dataset splitting (crucial to prevent data leakage).
  - ResNet50 transfer learning with PyTorch.
  - Grad-CAM heatmap visualization.
  - FastAPI inference backend.
  - React + Tailwind CSS web dashboard.
- **Out-of-Scope (for this prototype)**:
  - Clinical deployment or FDA clearance (strictly an educational research prototype).
  - 3D volumetric MRI analysis (we process 2D slice representations).
  - Advanced object detection / bounding box segmentation (we focus on classification + Grad-CAM activation mapping).

---

## 3. Development Methodology & Milestones

### Milestone 1: Research & Architecture Design (Current)
- Comprehensive review of reference repos and datasets.
- Documentation of architecture, data pipeline, and tech stack choices.

### Milestone 2: Dataset Engineering & Exploration
- Writing parser script for `.mat` files from Figshare.
- Splitting dataset strictly by **patient ID** (ensuring slices from the same patient never appear in both train and validation sets).
- Implementing robust data loaders and data augmentation strategies.

### Milestone 3: Model Training & Experimentation
- Setting up ResNet50 with pre-trained ImageNet weights.
- Fine-tuning strategy (freezing early layers, training classifier head and final residual blocks).
- Mixed precision training (`torch.cuda.amp`) to optimize for 4GB VRAM.
- Tracking metrics: Accuracy, Precision, Recall, F1-Score, Confusion Matrix.

### Milestone 4: Explainable AI (Grad-CAM)
- Hooking into the final convolutional layer (`layer4`) of ResNet50.
- Generating class activation maps and overlaying heatmaps onto MRI scans.

### Milestone 5: Backend API (FastAPI)
- Building robust FastAPI endpoints (`/predict`, `/health`).
- Loading model weights safely and handling image pre-processing on request.

### Milestone 6: Frontend Dashboard (React + Tailwind)
- Modern, clean UI featuring drag-and-drop MRI upload, prediction result card, confidence distribution, and Grad-CAM visualization comparison.

### Milestone 7: Integration & Hardware Benchmarking
- End-to-end testing on NVIDIA RTX 3050 4GB.
- Verification of inference latency, VRAM consumption, and model robustness.
