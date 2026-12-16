# NeuroScan AI 

**Deep Learning Brain Tumor Classification & Explainable AI (Grad-CAM) Web Application**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.5.1](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA 12.1](https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18.2-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-3.4-38B2AC?logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![Vite](https://img.shields.io/badge/Vite-5.1-646CFF?logo=vite&logoColor=white)](https://vitejs.dev/)
[![Tests Passing](https://img.shields.io/badge/Tests-60%2F60%20Passed-brightgreen)](https://docs.pytest.org/)

NeuroScan AI is an educational research prototype designed to classify brain tumors from contrast-enhanced magnetic resonance imaging (MRI) scans and provide visual interpretability through **Gradient-weighted Class Activation Mapping (Grad-CAM)**. Powered by a fine-tuned **ResNet50** convolutional neural network, a **React + Tailwind CSS** dashboard, and two inference paths, a local FastAPI backend for development and a Vercel-to-Hugging-Face serverless path for the public deployment, the system classifies supported 2D axial MRI slices into **Meningioma**, **Glioma**, or **Pituitary** tumors while surfacing the spatial regions influencing model logits.

## Live Application & Model

- **Live application:** [NeuroScan AI](https://neuroscan-ai-harshit-1619.vercel.app)
- **Hugging Face inference Space:** [NeuroScan Inference](https://huggingface.co/spaces/HarshitSoni1905/neuroscan-inference)
- **Hugging Face model repository:** [NeuroScan AI Model](https://huggingface.co/HarshitSoni1905/NeuroScan-AI-Model)
- **Source code:** [GitHub repository](https://github.com/Harshit-Soni-1905/NeuroScan-AI/tree/vercel-deployment)

The public frontend is hosted on Vercel. Its serverless API routes securely forward image uploads to the Hugging Face Gradio Space, where model inference and Grad-CAM generation run. The Hugging Face access token is stored as a server-side Vercel environment variable and is never included in the browser bundle. The local FastAPI backend remains available for development and research workflows; it is not the backend used by the public deployment.

---

## Educational Disclaimer & Regulatory Notice

> **IMPORTANT NOTICE**: NeuroScan AI is an **educational research prototype** for brain MRI tumor classification. It is **not a medical device** and must **not** be used for diagnosis, treatment decisions, patient triaging, or clinical care. Predictions and Grad-CAM visualizations are experimental model outputs and may be incorrect or misleading. Always consult board-certified radiologists and qualified medical professionals for clinical interpretation.
>
> This educational prototype has not been evaluated or cleared by the FDA, CE, or any healthcare regulatory authority. It has not been assessed or designed to demonstrate compliance with HIPAA or other healthcare privacy and regulatory frameworks. It should not be used to process identifiable patient health information (PHI).

---

## Project Visualizations

### 1. Dataset Characteristics & Class Distribution
The model was trained on the benchmark Jun Cheng Figshare cohort (3,064 pre-extracted 2D axial T1-weighted contrast-enhanced slices from 233 patients):

| Sample Slices by Tumor Class | Dataset Class & Patient Distribution |
| :---: | :---: |
| ![Sample MRI Classes](docs/images/1_sample_mri_classes.png) | ![Class Distribution](docs/images/4_class_distribution.png) |
| *Representative 2D axial T1-CE scans: Meningioma, Glioma, Pituitary.* | *Distribution of slices and unique patients across tumor classes.* |

---

### 2. Held-Out Test Evaluation: Confusion Matrix & ROC Curves
Evaluated on **474 held-out test images from 35 unseen patients** using strict patient-level separation:

| Test Set Confusion Matrix (Normalized) | Multi-Class ROC Curves (One-vs-Rest) |
| :---: | :---: |
| ![Test Confusion Matrix](reports/test_confusion_matrix.png) | ![Test ROC Curves](reports/test_roc_curves.png) |
| *Test Accuracy: **90.51%** (429/474 correct across 35 test patients).* | *Multiclass ROC-AUC: **0.9856** (Macro OvR).* |

---

### 3. Training & Validation Curves (Two-Phase Fine-Tuning)
Loss and accuracy trajectories across Phase A (frozen backbone, Epochs 1–10) and Phase B (layer4 fine-tuning, Epochs 11–15):

| Training & Validation Loss | Training & Validation Accuracy |
| :---: | :---: |
| ![Loss Curves](docs/images/training_validation_loss_curves.png) | ![Accuracy Curves](docs/images/training_validation_accuracy_curves.png) |
| *CrossEntropy loss trajectory reaching validation loss 0.1018 at Epoch 14.* | *Validation accuracy peak of **96.80%** (Macro F1: **0.9630**).* |

---

### 4. Grad-CAM Visual Interpretability
Grad-CAM generates coarse localization heatmaps targeting the predicted class on `model.layer4[-1]`, blended as a float32 linear overlay ($0.6 \cdot \text{Original} + 0.4 \cdot \text{Heatmap}_{\text{JET}}$):

![Grad-CAM Visual Explainability](docs/screenshots/gradcam-explanation.png)

*The explainability viewer displays a synchronized three-panel comparison: (1) original grayscale input slice, (2) Grad-CAM activation heatmap normalized via the OpenCV JET colormap, and (3) float32 blended overlay ($\alpha = 0.4$) visualizing the spatial distribution of class-discriminative activation patterns that contribute to the model's predicted class. Interactive controls allow toggling between full Triptych, Overlay Focus, and Heatmap Only modes.*

*Note: Grad-CAM visualizes the spatial distribution of class-discriminative activation patterns that contribute to the model's predicted class. It is an interpretability aid and **not** an anatomical segmentation mask, ground truth, or proof of clinical correctness.*

---

## Problem Statement & Motivation

Accurate differential diagnosis of primary intracranial neoplasms is a significant focus in neuro-oncology:
- **Gliomas** are intra-axial tumors originating in glial support tissue.
- **Meningiomas** arise from arachnoid cap cells of the meninges, typically displaying extra-axial dural attachment.
- **Pituitary Adenomas** develop in the sellar region.

When developing deep convolutional neural networks for medical imaging, standard training pipelines face known technical challenges:
1. **Patient-Level Data Leakage**: In medical imaging, multiple slices originate from the same patient. Randomly partitioning images across train and test sets allows networks to memorize patient-specific anatomical features rather than generalizable tumor patterns.
2. **Black-Box Opacity**: Standard classifiers output class logits without spatial context. Clinicians and researchers require interpretability tools to verify whether model activations align with relevant regions of interest.
3. **Shortcut Learning**: Models may exploit scanner noise, orientation markers, or intensity variations rather than pathology.

NeuroScan AI demonstrates an end-to-end educational prototype designed with **strict patient-level split isolation**, **deterministic reproducibility**, **transparent Grad-CAM saliency**, and a **security-conscious FastAPI backend**.

---

## Core Features

- **Strict Patient-Level Split Isolation**: Partitions 233 patients into Train (163), Validation (35), and Held-Out Test (35) sets with zero patient overlap, verified via automated test assertions.
- **ResNet50 Transfer Learning**: Pretrained ImageNet-1K residual backbone with custom 3-class classification head (`2048 -> 3`) and two-phase fine-tuning.
- **Class Imbalance Mitigation**: Inverse class-frequency weighting computed exclusively from training patient labels.
- **Explainable AI (Grad-CAM)**: Native PyTorch hook integration targeting `layer4[-1]` with bilinear upsampling to $224 \times 224$ and OpenCV JET blending.
- **Deterministic Reproducibility Framework**: Centralized seeding across Python, NumPy, PyTorch CPU/CUDA, cuDNN determinism flags, worker subprocesses, and manifest SHA-256 provenance tracking.
- **Security-Conscious FastAPI Backend**:
  - Constant-time `X-API-Key` verification via `secrets.compare_digest`.
  - Process-local in-memory rate limiting (`slowapi`) on inference routes.
  - Chunked streaming upload protection (10 MB ceiling, 64 KB buffers) preventing unbounded RAM allocation.
  - Least-privilege CORS configuration restricted to local development origins.
  - Thread-safe singleton `ModelService` with re-entrant CUDA locking.
- **Responsive React 18 Dashboard**: Drag-and-drop axial slice uploader, local image preview, animated probability gauges, built-in synthetic demo scan generator, and interactive Grad-CAM triptych viewer.
- **Automated Verification**: Comprehensive test suite with 60 passing unit and integration tests (36 ML tests + 24 API tests).

---

## Application Screenshots

The NeuroScan AI web client (`frontend/`) provides an interactive single-page dashboard built with React 18 and Tailwind CSS for real-time MRI upload, classification inference, and Grad-CAM interpretability visualization.

### 1. Dashboard Overview & Workspace State
The primary user interface featuring sticky system monitoring, active compute device indicators, model training specifications, and the dual-column upload workspace:

![NeuroScan AI Dashboard](docs/screenshots/dashboard.png)

*The dashboard landing view displays live system status (`System Ready`), hardware acceleration (`CUDA`), training epoch (`Epoch: 14`), and validation Macro F1 score (`0.9630`). The left panel provides a drag-and-drop MRI upload zone with one-click synthetic lesion generators (`Simulated Glioma`, `Simulated Meningioma`, `Simulated Pituitary`) for instant workflow demonstration. **These synthetic samples are generated via HTML Canvas to demonstrate the upload and application workflow; they are not real MRI scans, and predictions generated from them are not meaningful medical classification results and must not be used to evaluate model performance.** Accompanied by the deep learning model specifications card.*

---

### 2. Model Classification & Probability Distribution
Real-time classification result after analyzing a representative contrast-enhanced T1-weighted axial slice (`validation_meningioma.png`):

![Model Classification Result](docs/screenshots/prediction.png)

*The classification card renders the primary prediction outcome (**Meningioma**, Class 0) with **98.5% confidence** alongside an anatomical description. The animated probability distribution bars detail raw softmax outputs (Meningioma: `98.46%`, Glioma: `1.49%`, Pituitary: `0.04%`), model metadata, execution latency, and stateless in-memory execution confirmation.*

---

### 3. Grad-CAM Visual Explainability (Triptych View)
Synchronized visual activation mapping highlighting discriminative regions computed from `model.layer4[-1]`:

![Grad-CAM Visual Explainability](docs/screenshots/gradcam-explanation.png)

*The explainability viewer displays a synchronized three-panel comparison: (1) original grayscale input slice, (2) Grad-CAM activation heatmap normalized via the OpenCV JET colormap, and (3) float32 blended overlay ($\alpha = 0.4$) visualizing the spatial distribution of class-discriminative activation patterns that contribute to the model's predicted class. Interactive controls allow toggling between full Triptych, Overlay Focus, and Heatmap Only modes.*

---

## System Architecture

```mermaid
flowchart TD
    subgraph Browser["User Browser"]
        UI["React 18 + Vite + Tailwind dashboard"]
        Upload["MRI image upload"]
        Viewer["Prediction card + Grad-CAM viewer"]
        UI --> Upload
        UI --> Viewer
    end
    subgraph Vercel["Vercel Production Deployment"]
        Routes["Serverless API routes"]
        Health["GET /api/health"]
        Predict["POST /api/predict"]
        Explain["POST /api/explain"]
        Secret["HF_TOKEN server-side environment variable"]
        Routes --> Health
        Routes --> Predict
        Routes --> Explain
        Secret -. "Authorization token" .-> Routes
    end
    subgraph HuggingFace["Hugging Face Space"]
        Gradio["Gradio API"]
        Model["ResNet50 three-class classifier"]
        GradCAM["Grad-CAM generation"]
        Gradio --> Model
        Model --> GradCAM
    end
    Upload -->|"Multipart PNG/JPEG"| Predict
    Upload -->|"Multipart PNG/JPEG"| Explain
    UI -->|"Health status"| Health
    Predict -->|"Authenticated request"| Gradio
    Explain -->|"Authenticated request"| Gradio
    Gradio -->|"Prediction / heatmap / overlay"| Routes
    Routes -->|"JSON response"| Viewer
    subgraph Local["Local Development Path (separate)"]
        FastAPI["FastAPI backend on 127.0.0.1:8000"]
        LocalModel["Local ResNet50 checkpoint"]
        FastAPI --> LocalModel
    end
```

---

## Dataset Description & Partitioning Strategy

NeuroScan AI utilizes the benchmark **Brain Tumor Dataset** published by Jun Cheng et al. via Figshare (Article ID: `1512427`).

- **Modality**: Pre-extracted 2D axial T1-weighted contrast-enhanced brain MRI images.
- **Cohort Size**: 3,064 individual 2D axial slices across 233 distinct patients.
- **Raw File Format**: MATLAB v7.3 HDF5 structures (`.mat`), parsed into arrays using `h5py` and `scipy.io`.
- **Image Dimensions**:
  - **3,049 slices** ($99.51\%$) are $512 \times 512$ pixels.
  - **15 slices** ($0.49\%$) are $256 \times 256$ pixels (all 15 belong to Patient `108931`, Pituitary class).
  - All images in the dataset are square; no non-square dimensions ($256 \times 512$) exist.
  - During preprocessing, all slices are bilinearly interpolated to $224 \times 224$ for ResNet50 input.
- **Orientation**: Pre-extracted 2D axial slices exclusively. The model is trained strictly on 2D axial slices; no coronal or sagittal images are present or used. **Coronal and sagittal acquisitions are not validated or supported by the trained model.**

### Patient-Level Partitioning
To prevent patient-overlap data leakage, splitting is strictly enforced at the **Patient ID** level:

| Split | Patient Count | Patient % | Slice Count | Slice % | Patient Overlap |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Training Set** | 163 | 70.0% | 2,152 | 70.2% | **0 patients** |
| **Validation Set** | 35 | 15.0% | 438 | 14.3% | **0 patients** |
| **Held-Out Test Set** | 35 | 15.0% | 474 | 15.5% | **0 patients** |
| **Total** | **233** | **100.0%** | **3,064** | **100.0%** | **Strict Patient Isolation** |

### Class Distribution
| Class Index | Tumor Class | Total Slices | Unique Patients | Anatomical / Clinical Origin |
| :---: | :--- | :---: | :---: | :--- |
| `0` | **Meningioma** | 708 | 82 | Extra-axial; arises from arachnoid cap cells of the meninges. |
| `1` | **Glioma** | 1,426 | 89 | Intra-axial; originates in glial support tissue. |
| `2` | **Pituitary Tumor** | 930 | 62 | Sellar region; adenomas of the pituitary gland. |

### Closed-World Classifier Boundaries
The model operates under closed-world assumptions:
- **Three Output Classes**: The model has three output classes (Meningioma, Glioma, Pituitary).
- **No Normal/Healthy Class**: The dataset contains no healthy brain scans or non-neoplastic control tissue.
- **No Out-of-Distribution (OOD) Rejection**: The network does not include an explicit OOD detection or rejection module.
- **Mandatory 3-Class Assignment**: Every accepted image receives one of the three class predictions because the final softmax activation normalizes probabilities to sum to $1.0$.
- **Unreliable Confidence on Unfamiliar Inputs**: Confidence values are **not** reliable measures of diagnostic certainty on unfamiliar inputs (such as non-brain photographs, healthy brain scans, unrepresented pathologies, or non-axial acquisitions).

---

## MRI Signal Intensity & Preprocessing Pipeline

MRI scanner signal values are arbitrary, unitless radiofrequency intensities ($0.00$ to $12,728.00$ in this cohort) determined by scanner gain and pulse sequences. **They are not calibrated physical measurements and are not Hounsfield Units (HU).**

Every input slice undergoes a deterministic 4-step preprocessing pipeline:

```
[Uploaded MRI Image]
        |
        v
1. Decode image and convert to grayscale
        |
        v
2. Per-image min-max normalization
        |
        v
3. Replicate grayscale into 3 channels
        |
        v
4. Resize to 224 x 224
        |
        v
5. Apply ImageNet normalization
        |
        v
[Model Input: 1 x 3 x 224 x 224]
```

---

## Model Architecture & Two-Phase Training

### ResNet50 Transfer Learning Architecture
The classification backbone is a 50-layer deep residual network (`torchvision.models.resnet50`):
- **Feature Extractor**: Residual bottleneck blocks organized into 4 stages (`layer1` to `layer4`).
- **Target Conv Block**: `model.layer4[-1]` (Bottleneck Block 2) outputs 2,048 feature channels with spatial dimensions $7 \times 7$.
- **Classification Head**: Replaces original `nn.Linear(2048, 1000)` with `nn.Linear(2048, 3)`.
- **Verified PyTorch Parameter Counts**:
  - **Total Parameters**: **23,514,179**
  - **Phase A Trainable Parameters**: **6,147** (`fc` layer only; 23,508,032 frozen)
  - **Phase B Trainable Parameters**: **14,970,883** (`layer4` + `fc` layer; 8,543,296 frozen)

### Two-Phase Training Strategy

```
Phase A: Warmup Classification Head (Epochs 1-10)
+-----------------------------------------------+
| Backbone Frozen: conv1, layer1, layer2,       |
| layer3, layer4 (requires_grad = False)        |
| Head Trainable: fc layer only (2048 -> 3,     |
| 6,147 parameters)                             |
| Optimizer: AdamW (lr = 3e-4, weight_decay     |
| = 1e-4)                                       |
| Scheduler: StepLR (step_size = 10,            |
| gamma = 0.1)                                  |
| Batch Size: 4 with Mixed Precision            |
| (torch.amp.autocast with GradScaler)          |
+-----------------------------------------------+
                        |
                        v (Epoch 10 Transition)
Phase B: Deep Fine-Tuning (Epochs 11-15)
+-----------------------------------------------+
| Backbone Partially Unfrozen: layer4 residual  |
| blocks unfrozen (requires_grad = True)        |
| Head Trainable: fc layer (total 14,970,883    |
| trainable parameters)                         |
| Early Layers Frozen: conv1, layer1, layer2,   |
| layer3 remain frozen (8,543,296 parameters)   |
| Optimizer: AdamW (reduced lr = 1e-4 for       |
| stable weight updates)                        |
+-----------------------------------------------+
```

### Inverse Class-Frequency Loss Weighting
To address majority-class representation of Gliomas ($1,426$ images vs. $708$ Meningiomas), inverse frequency class weights were calculated **exclusively from the 2,152 training split images**:
$$w_c = \frac{N_{\text{train}}}{C \cdot N_c}$$
Weights applied in `nn.CrossEntropyLoss(weight=class_weights)`:
- Meningioma: $w_0 \approx 1.2721$
- Glioma: $w_1 \approx 0.6974$
- Pituitary: $w_2 \approx 1.4870$

---

## Evaluation Metrics & Performance Breakdown

### Validation Set vs. Held-Out Test Set Performance

The model checkpoint was selected based on validation performance at **Epoch 14** and evaluated on the held-out test split:

| Evaluation Metric | Prior Validation Value (Epoch 14) | Held-Out Test Set Value (Unseen) | Cohort Delta |
| :--- | :---: | :---: | :---: |
| **Cohort Size** | 438 images (35 patients) | **474 images (35 patients)** | +36 images |
| **Accuracy** | **96.80%** (0.9680) | **90.51%** (0.9051) | -6.29% |
| **Macro F1-Score** | **0.9630** | **0.8964** | -0.0666 |
| **Macro Precision** | 0.9671 | **0.8959** | -0.0712 |
| **Macro Recall** | 0.9597 | **0.8971** | -0.0626 |
| **Weighted F1-Score** | — | **0.9053** | — |
| **Multiclass ROC-AUC (OvR)** | — | **0.9856** | — |
| **Cross-Entropy Loss** | 0.1018 | **0.2280** | +0.1262 |

*Generalization Note: Patient-level splitting was enforced to eliminate patient-overlap leakage across train, val, and test splits; validation (F1: 0.9630) and held-out test (F1: 0.8964) reflect performance on distinct patient cohorts.*

### Per-Class Test Performance Breakdown
Computed on the 474 held-out test images across 35 unseen patients:

| Tumor Class | Test Support | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC (One-vs-Rest) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Meningioma** | 117 | 0.8250 | 0.8462 | 0.8354 | 0.9751 |
| **Glioma** | 217 | 0.9352 | 0.9309 | 0.9330 | 0.9891 |
| **Pituitary Tumor** | 140 | 0.9275 | 0.9143 | 0.9209 | 0.9925 |
| **Macro Average** | **474** | **0.8959** | **0.8971** | **0.8964** | **0.9856** |
| **Weighted Average** | **474** | **0.9057** | **0.9051** | **0.9053** | — |

### Confusion Matrix (Test Set: 474 Slices)
```
                  Predicted Meningioma    Predicted Glioma    Predicted Pituitary    Class Sensitivity
True Meningioma            99                     8                   10                  84.62%
True Glioma                15                    202                   0                  93.09%
True Pituitary              6                      6                 128                  91.43%
```

- **Total Misclassifications**: 45 out of 474 test images ($9.49\%$).
- **Distribution of Errors**: 15 Gliomas were classified as Meningioma, 8 Meningiomas as Glioma, 10 Meningiomas as Pituitary, 6 Pituitary as Meningioma, and 6 Pituitary as Glioma. Zero Gliomas were classified as Pituitary.

---

## Grad-CAM Visual Interpretability Pipeline

### Mathematical Formulation
Grad-CAM computes visual localization heatmaps for class $c$ by capturing gradients flowing into the final convolutional feature maps:

1. **Target Class Logit ($y^c$)**: The unnormalized class score output by the linear classification head.
2. **Convolutional Activations ($A^k$)**: The spatial activation maps generated by layer $k$ of `model.layer4[-1]` ($2048$ feature channels, spatial size $7 \times 7$).
3. **Neuron Importance Weights ($\alpha_k^c$)**: Calculated via Global Average Pooling (GAP) of gradients:
   $$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^H \sum_{j=1}^W \frac{\partial y^c}{\partial A_{i,j}^k}$$
   where $Z = H \times W = 49$.
4. **Linear Combination and Rectification**:
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)$$
   ReLU retains features that positively correlate with the target class score.
5. **Bilinear Upsampling & Normalization**: The coarse $7 \times 7$ map is upsampled to input resolution ($224 \times 224$) and normalized to $[0.0, 1.0]$:
   $$\text{Heatmap} = \frac{L^c - \min(L^c)}{\max(L^c) - \min(L^c) + \epsilon}$$
6. **Float32 Linear Overlay Blending**:
   $$\text{Overlay} = (1 - \alpha) \cdot \text{Original}_{\text{RGB}} + \alpha \cdot \text{Heatmap}_{\text{JET}}$$
   with blending factor $\alpha = 0.40$.

---

## Technology Stack

| Layer | Technology | Version | Purpose |
| :--- | :--- | :--- | :--- |
| **Deep Learning Framework** | **PyTorch** | `2.5.1+cu121` | ResNet50 model definition, GPU autograd, Grad-CAM backpropagation |
| **Computer Vision** | **Torchvision** | `0.20.1+cu121` | ImageNet-1K pretrained weights and image transforms |
| **Image Processing** | **OpenCV** & **Pillow** | `opencv>=4.8.0`, `pillow>=10.0.0` | Grayscale decoding, JET colormap mapping, float32 overlay blending |
| **Scientific Computing** | **NumPy**, **SciPy**, **h5py** | `numpy>=2.0.0`, `scipy>=1.10.0`, `h5py` | HDF5 v7.3 MAT parsing, array manipulation, metric aggregation |
| **Evaluation Metrics** | **scikit-learn**, **Pandas** | `scikit-learn>=1.3.0`, `pandas>=2.0.0` | Macro F1, confusion matrices, ROC-AUC OvR curves, manifest indexing |
| **Backend REST API** | **FastAPI** & **Starlette** | `fastapi>=0.110.0` | Asynchronous REST API framework |
| **ASGI Web Server** | **Uvicorn** | `uvicorn>=0.29.0` | ASGI server with hot-reloading for local development |
| **Rate Limiting** | **slowapi** | `slowapi` | Process-local in-memory client IP rate limiting |
| **Frontend Framework** | **React** | `18.2.0` | Component UI and state coordination |
| **Build Tooling** | **Vite** | `5.1.6` | ESM development server and bundler |
| **Styling & Icons** | **Tailwind CSS**, **Lucide** | `tailwindcss^3.4.1`, `lucide-react` | Dark slate medical theme, responsive layout, iconography |
| **Automated Testing** | **pytest** | `pytest>=9.0.0` | Unit and integration test suite across ML and API layers |

---

## Hardware & Inference Benchmarks

Benchmarked on an **NVIDIA GeForce RTX 3050 Laptop GPU** (4.0 GB VRAM) running PyTorch `2.5.1+cu121` on Windows 11 with CUDA `12.1` (`torch.cuda.synchronize()` enforced). Metrics from `reports/benchmark_results_recovered.json` (50 iterations per phase, batch size 1, using the official Epoch 14 checkpoint):

| Pipeline Stage | Sample Size | Mean Latency ($ms$) | Median Latency ($ms$) | p95 Latency ($ms$) | Min / Max ($ms$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Image Preprocessing** | 50 runs | **7.16 ms** | 6.92 ms | 8.33 ms | 5.92 / 9.78 ms |
| **2. GPU Prediction Forward Pass** | 50 runs | **11.12 ms** | 9.97 ms | 16.89 ms | 7.39 / 23.44 ms |
| **3. Grad-CAM Backprop & Weights** | 50 runs | **100.81 ms** | 95.73 ms | 120.54 ms | 86.69 / 189.03 ms |
| **4. OpenCV Float32 Overlay Blending** | 50 runs | **8.23 ms** | 7.98 ms | 9.78 ms | 7.36 / 10.86 ms |
| **Total Execution Pipeline** | 50 runs | **138.24 ms** | **136.69 ms** | **149.09 ms** | **121.36 / 230.86 ms** |

### GPU Memory Profile (RTX 3050 4GB)
- **Steady-State Allocated Memory**: 407.94 MB
- **Steady-State Reserved Memory**: 516.00 MB
- **Peak Allocated Memory**: **501.34 MB**
- **Peak Reserved Memory**: **516.00 MB**
- **Total VRAM Utilization**: **12.60%** of 4,095.5 MB capacity

---

## Installation & Quickstart Guide

### Prerequisites
- **Operating System**: Windows 10/11, Ubuntu 22.04+, or macOS (Apple Silicon supported on CPU)
- **Python**: Version `3.11` recommended
- **Node.js**: Version `18.0.0+` and `npm`
- **GPU (Optional)**: NVIDIA GPU with CUDA 12.1+ support (CPU fallback supported)

---

### Step 1: Clone Repository & Create Virtual Environment

```bash
# Clone the repository
git clone https://github.com/Harshit-Soni-1905/NeuroScan-AI.git
cd NeuroScan-AI

# Create Python virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Windows (Command Prompt):
.venv\Scripts\activate.bat
# Linux / macOS:
source .venv/bin/activate
```

---

### Step 2: Install Python Dependencies

```bash
# Install PyTorch with CUDA 12.1 wheel support and core dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Install rate limiting, HDF5 parser, and testing dependencies
pip install slowapi h5py pytest
```

---

### Step 3: Configure Environment Variables

The following variables configure the **local FastAPI backend**. They are not the credentials used by the public Vercel deployment.

```bash
# Copy the environment template
cp .env.example .env
```

Edit `.env` for local backend development:
```ini
API_HOST=127.0.0.1
API_PORT=8000
DEBUG=True
API_KEY_ENABLED=true
NEUROSCAN_API_KEY=your-secure-random-api-key-here
CHECKPOINT_PATH=checkpoints/best_model.pth
DEVICE=cuda
```

**Production on Vercel:** Configure `HF_TOKEN` in the Vercel project environment variables for the environments you deploy. Keep it server-side. Do not create a `VITE_HF_TOKEN` variable or place the token in frontend code. The Vercel API routes read `HF_TOKEN` on the server and use it to authenticate with the Hugging Face Space.

---

### Step 4: Dataset Acquisition & Preprocessing

The raw dataset contains MATLAB `.mat` files from Figshare:
1. **Download Raw Data**: Obtain the Jun Cheng Brain Tumor Dataset from Figshare (Dataset ID: `1512427`).
2. **Place Raw Files**: Extract the `.mat` files into `data/raw/` (`data/raw/1.mat` through `data/raw/3064.mat`).
3. **Execute Dataset Parsing & Splitting**:
   ```powershell
   # Parse MAT files, extract slices, and generate manifest.csv
   python src/data/mat_parser.py

   # Generate patient-level splits (splits.json) with zero patient overlap
   python src/data/split_dataset.py
   ```

---

### Step 5: Model Checkpoint Acquisition

Model weights (`best_model.pth`) have a file size of **204.25 MB** (214,173,790 bytes) because the checkpoint contains the ResNet50 model weights, the full AdamW optimizer state (momentum and variance buffers for Phase B parameters), learning rate scheduler state, epoch metadata, and reproducibility tracking. Checkpoint files are excluded from git tracking via `.gitignore`.

**Option A: Pre-Trained Weights (External Download)**
- Download `best_model.pth` from your release hosting location and place it at:
  ```
  checkpoints/best_model.pth
  ```
- Verify SHA-256 integrity:
  ```powershell
  Get-FileHash -Path "checkpoints/best_model.pth" -Algorithm SHA256
  # Expected: 3205ebed0f53bbcb7b46156367c5ccd1a7a8897e497cd8549fb0fed8030fd792
  ```

**Option B: Train From Scratch**
```powershell
# Set deterministic environment variables (PowerShell)
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:PYTHONHASHSEED = "42"

# Execute two-phase training (Phase A: 10 epochs, Phase B: 5 epochs)
python scripts/train.py
```

---

### Step 6: Launch the Local FastAPI Backend

```bash
# Start backend on http://127.0.0.1:8000
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```
- Interactive Swagger API Documentation: `http://127.0.0.1:8000/docs`
- ReDoc Documentation: `http://127.0.0.1:8000/redoc`
- Service Health Status: `http://127.0.0.1:8000/health`

---

### Step 7: Run the Frontend

For frontend development and layout work, start the Vite development server:
```bash
cd frontend
npm install
npm run dev
```
- Open the URL printed by Vite, normally `http://127.0.0.1:3000`.
- **Important:** Vite serves the React interface only. The production `/api/*` endpoints are Vercel serverless functions and are not started by `npm run dev` alone. For a complete production-like local run, use the Vercel CLI with the project linked and `HF_TOKEN` configured in the local Vercel environment.
- The public, fully integrated application is available at [neuroscan-ai-harshit-1619.vercel.app](https://neuroscan-ai-harshit-1619.vercel.app).

---

## Local FastAPI API Endpoints

The endpoints in this section document the **local FastAPI backend** started in Step 6. They are not the public production API. The deployed React application uses the Vercel routes `/api/health`, `/api/predict`, and `/api/explain`, which proxy requests to the Hugging Face Space.

### 1. Health Check (`GET /health`)
Local FastAPI endpoint reporting backend health, model load status, active device, and validation macro F1.

```bash
curl -X GET "http://127.0.0.1:8000/health"
```

**Response (200 OK):**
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

---

### 2. Predict Tumor (`POST /predict`)
Accepts an image file (`multipart/form-data`) and requires a valid `X-API-Key` header.

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "X-API-Key: your-secure-random-api-key-here" \
  -F "file=@sample_mri.png"
```

*Use a local MRI scan file named `sample_mri.png` (or any PNG/JPEG axial brain MRI slice). You can obtain sample images from the Figshare dataset after Step 4, or use the built-in synthetic demo generator in the web dashboard.*

**Response (200 OK):**
```json
{
  "predicted_class": "Meningioma",
  "predicted_class_index": 0,
  "confidence": 0.9846,
  "probabilities": {
    "Meningioma": 0.9846,
    "Glioma": 0.0149,
    "Pituitary": 0.0004
  },
  "model_name": "ResNet50BrainTumor",
  "inference_time_ms": 11.12
}
```

---

### 3. Explain Tumor (`POST /explain`)
Generates classification probabilities plus base64-encoded PNGs of the Grad-CAM activation heatmap and blended overlay.

```bash
curl -X POST "http://127.0.0.1:8000/explain?target_class=0" \
  -H "X-API-Key: your-secure-random-api-key-here" \
  -F "file=@sample_mri.png"
```

*Use a local MRI scan file named `sample_mri.png`. The optional `target_class` parameter (0=Meningioma, 1=Glioma, 2=Pituitary) specifies which class to explain; if omitted, the model's predicted class is used.*

**Response (200 OK):**
```json
{
  "predicted_class": "Meningioma",
  "predicted_class_index": 0,
  "confidence": 0.9846,
  "probabilities": {
    "Meningioma": 0.9846,
    "Glioma": 0.0149,
    "Pituitary": 0.0004
  },
  "heatmap_base64": "iVBORw0KGgoAAAANSUhEUgAA...",
  "overlay_base64": "iVBORw0KGgoAAAANSUhEUgAA...",
  "model_name": "ResNet50BrainTumor",
  "target_class_explained": "Meningioma",
  "disclaimer": "Educational and research prototype only. Not for clinical diagnostic use."
}
```

---

## Reproducibility & Testing

### Centralized Determinism Controls
NeuroScan AI implements centralized reproducibility controls in `src/utils/reproducibility.py`:
- **PRNG Synchronization**: Synchronizes `random`, `np.random`, `torch.manual_seed`, and `torch.cuda.manual_seed_all` to `seed=42`.
- **cuDNN Flags**: Forces `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False`.
- **Deterministic GEMM**: Enforces `os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"` and `torch.use_deterministic_algorithms(True)`.
- **DataLoader Isolation**: Attaches dedicated `torch.Generator` seeds and `seed_worker` functions to worker subprocess pools.
- **Manifest Cryptographic Digest**: Computes SHA-256 hashes of `manifest.csv` (`4b68eefad43111f153a8080fcfbb7e1136bfe611ec5ae31bf9bbd414a921d7b1`).

### Test Split Isolation Terminology
There is an engineering distinction between:
1. **Inspecting Split Metadata**: Reading partition metadata (`splits.json`, `manifest.csv`) during automated tests (such as `test_patient_level_split_zero_leakage`) to mathematically verify zero patient overlap across splits.
2. **Model Inference or Evaluation**: Executing model forward passes or computing loss metrics on held-out test image tensors.

Automated unit tests inspect partition metadata to verify split integrity, but held-out test image tensors are never loaded for model inference during testing or development audits.

### Executing the Test Suite
```bash
# Run all 60 automated unit and integration tests
python -m pytest tests/ backend/tests/ -v
```

---

## Operational Limitations & Security Notice

1. **Local API Key Exposure**: The legacy/local Vite environment variable `VITE_NEUROSCAN_API_KEY`, if used, is bundled into compiled client JavaScript and is visible to browser users. It must not be used for public production authentication. The current production frontend does not send this key: it calls same-origin Vercel serverless routes, and the Hugging Face `HF_TOKEN` is read only on the server. Never expose `HF_TOKEN` through a `VITE_*` variable or frontend source code.
2. **Process-Local GPU Inference Lock**: The model backend uses a process-local lock (`_inference_lock` in `ModelService`) to synchronize CUDA forward passes and backward Grad-CAM hooks. Multi-worker GPU deployment (`uvicorn --workers > 1`) on a single GPU is unsupported without additional external coordination mechanisms (such as centralized request queues, IPC, or Redis).
3. **Unencrypted HTTP Development**: The local prototype operates over plain HTTP and does not provide TLS encryption; traffic is unencrypted in transit.
4. **2D Slices vs. 3D Volumes**: The system processes pre-extracted 2D axial slices and does not support native 3D volumetric DICOM series or NIfTI files (`.dcm`, `.nii`, `.nii.gz`).

---

## Future Improvements & Roadmap

- [ ] **3D Volumetric Architectures**: Transition from 2D ResNet50 transfer learning to 3D convolutional models (e.g., 3D ResNet, UNet, or Med3D) capable of consuming full volumetric DICOM / NIfTI MRI series across axial, coronal, and sagittal planes.
- [ ] **Out-of-Distribution (OOD) Detection**: Integrate Mahalanobis distance scoring, energy-based OOD rejection, or Monte Carlo Dropout uncertainty estimation to reject non-brain images and healthy scans.
- [ ] **Conformal Prediction**: Provide distribution-free prediction sets with mathematical guarantees on error rates.
- [ ] **Production Gateway & TLS**: Implement a production reverse proxy (Nginx or Envoy) terminating HTTPS/TLS with server-side session authentication (OAuth2/OIDC) to eliminate client-side key exposure.
- [ ] **Distributed GPU Queuing**: Decouple FastAPI endpoints from GPU execution using Celery, Redis, or Ray Serve for multi-worker asynchronous task dispatch.

---

## License & Acknowledgements

### License
The NeuroScan AI project code is licensed under the **MIT License** (see [LICENSE](LICENSE)).

The Jun Cheng Brain Tumor Dataset is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.

Third-party libraries, datasets, and external assets remain subject to their respective licenses and terms.

### Dataset License & Attribution
Source: [Jun Cheng, Brain Tumor Dataset, Figshare](https://doi.org/10.6084/m9.figshare.1512427)

License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Dataset-derived figures and visualizations in this repository have been adapted for research and demonstration purposes. Credit for the original dataset belongs to Jun Cheng and the original contributors. This project is independent and is not endorsed by the dataset authors.

### Dataset Citation
If you use the dataset or reference this project, cite the original Figshare dataset publication:

```bibtex
@article{cheng2015brain,
  title={Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition},
  author={Cheng, Jun and Huang, Wei and Tao, Shenghai and Lu, Chen and Zhu, Zhiwei and Shen, Zhenyu and Zou, Jiashen},
  journal={PLOS ONE},
  volume={10},
  number={10},
  pages={e0140381},
  year={2015},
  publisher={Public Library of Science},
  doi={10.1371/journal.pone.0140381}
}

@dataset{cheng2017figshare,
  title={brain tumor dataset},
  author={Cheng, Jun},
  year={2017},
  publisher={figshare},
  version={5},
  doi={10.6084/m9.figshare.1512427.v5}
}
```

### Acknowledgements
- The PyTorch and torchvision teams for deep learning and model implementations.
- Ramprasaath R. Selvaraju et al. for the Grad-CAM interpretability formulation (*ICLR 2017*).
- Jun Cheng and collaborators for releasing and maintaining the Figshare brain tumor dataset.

---

*NeuroScan AI — Educational Research Prototype. Built with PyTorch, FastAPI, and React.*
