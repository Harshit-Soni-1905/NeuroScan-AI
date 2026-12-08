# NeuroScan AI: Frontend Web Dashboard Documentation 💻🧠

## 1. Overview
The NeuroScan AI frontend is a modern, high-performance, responsive clinical research web application built with **React 18**, **Vite**, and **Tailwind CSS**. It provides clinicians, researchers, and students with an intuitive user interface to upload single-slice brain MRI scans, inspect ResNet50 classification confidence distributions, and visualize **Grad-CAM (Gradient-Weighted Class Activation Mapping)** localization heatmaps in real time.

---

## 2. Architecture & File Structure

```
frontend/
├── index.html                   # HTML5 shell with Inter typography & viewport metas
├── package.json                 # React 18, Vite, Tailwind CSS, Lucide React dependencies
├── vite.config.js               # Dev server configuration (Port 3000, API proxy)
├── tailwind.config.js           # Medical dark/slate color palette & brand tokens
├── postcss.config.js            # Tailwind & Autoprefixer plugin configuration
├── README.md                    # Setup and run commands
└── src/
    ├── main.jsx                 # React root renderer
    ├── App.jsx                  # Main dashboard container & state coordinator
    ├── index.css                # Global styles, scrollbars, Tailwind directives
    ├── services/
    │   └── api.js               # Clean fetch client interfacing with FastAPI backend
    └── components/
        ├── Navbar.jsx           # Sticky navigation with real-time /health monitor & device badge
        ├── DisclaimerBanner.jsx # Educational/research disclaimer banner
        ├── FileUpload.jsx       # Drag-and-drop uploader with preview & synthetic demo loader
        ├── PredictionCard.jsx   # Predicted class badge, confidence gauge, probability bars
        └── GradCAMViewer.jsx    # Triptych (Original, Heatmap, Overlay) & Focus mode viewer
```

---

## 3. Component Details & Capabilities

### A. Navigation & Health Monitor (`Navbar.jsx`)
- Automatically polls `GET /health` on mount and every 30 seconds.
- Displays compute device (`CUDA` vs `CPU`), checkpoint training epoch (`Epoch 14`), and validation Macro F1 score (`0.9630`).
- Provides visual indicators: **Green (System Ready)** when backend and model are loaded; **Red (Offline)** if the backend server is unreachable.

### B. MRI File Uploader (`FileUpload.jsx`)
- Interactive drag-and-drop zone and standard file browser trigger.
- **Client-Side Validation**:
  - Enforces supported extensions: `.png`, `.jpg`, `.jpeg`.
  - Enforces file size ceiling: $\le 10$ MB.
- **Immediate Local Preview**: Uses `URL.createObjectURL` to render instantaneous previews without server roundtrips.
- **Built-in Demo Generator**: Includes one-click simulated lesion generators (Glioma, Meningioma, Pituitary) allowing instant end-to-end testing even without an external MRI dataset on hand.

### C. Prediction & Probability Meter (`PredictionCard.jsx`)
- Displays primary classification outcome:
  - **Meningioma** (Class 0 — Indigo)
  - **Glioma** (Class 1 — Rose)
  - **Pituitary** (Class 2 — Cyan)
- Softmax confidence percentage and end-to-end execution latency in milliseconds ($ms$).
- Animated horizontal probability meters for all 3 classes.
- Clinical anatomical descriptions explaining tumor origins.

### D. Grad-CAM Explainability Viewer (`GradCAMViewer.jsx`)
- **Triptych Comparison View**:
  1. *Original MRI*: Grayscale contrast-enhanced slice.
  2. *Grad-CAM Heatmap*: OpenCV `COLORMAP_JET` normalized activation map ($[0.0, 1.0]$) targeting the predicted class on `model.layer4[-1]`.
  3. *Blended Overlay*: Float32 linear combination ($\text{Overlay} = 0.6 \cdot \text{Original} + 0.4 \cdot \text{Heatmap}$).
- **Focus Modes**: Toggle full-width focus view on the overlay or activation heatmap.
- **Export Capabilities**: One-click download buttons to export high-resolution PNGs of heatmaps and blended overlays.
- **Mathematical Breakdown**: Displays the exact equation governing neuron importance weights $\alpha_k^c$ and ReLU activation combination.

### E. Clinical Disclaimer Banner (`DisclaimerBanner.jsx`)
- Prominently informs users that the application is an academic research prototype, not cleared by FDA/CE as a medical diagnostic device, and that Grad-CAM heatmaps reflect convolutional correlation rather than anatomical segmentation.

---

## 4. API Client Service (`src/services/api.js`)

| Function | Endpoint | Description |
| :--- | :--- | :--- |
| `checkHealth()` | `GET /health` | Fetches backend operational status, model loaded flag, device, and metrics. |
| `predictImage(file)` | `POST /predict` | Submits image via `multipart/form-data`, returning 3-class probabilities and inference time. |
| `explainImage(file, targetClass)` | `POST /explain` | Submits image and returns classification probabilities plus base64 PNGs of Grad-CAM heatmap and overlay. |

---

## 5. Running the Application Locally

### Step 1: Start the FastAPI Backend
In the project root (`C:\MyWork\Projects\NeuroScan`):
```powershell
.venv\Scripts\python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```
- Verify `http://127.0.0.1:8000/health` returns `status: "healthy"`.

### Step 2: Launch the React Frontend
In a separate terminal inside `frontend/`:
```bash
cd frontend
npm install
npm run dev
```
- Open `http://localhost:3000` (or `http://localhost:5173`) in your browser to interact with the full-stack system.

---

## 6. Operational & Closed-World Limitations
- **Client-Side API Key Exposure**: The environment variable `VITE_NEUROSCAN_API_KEY` is bundled directly into the compiled client JavaScript assets at build time by Vite. Anyone inspecting client network requests or browser source bundles can see the key. Consequently, this authentication pattern is strictly suitable for local and internal demonstration prototypes only.
- **Process-Local GPU Inference Lock**: The backend's thread lock (`_inference_lock`) is process-local and synchronizes CUDA operations within a single process.
- **Multi-Worker Deployment Unsupported**: Deploying multi-worker processes (`uvicorn --workers > 1`) on a single GPU is unsupported without external coordination mechanisms (e.g., centralized request queues, IPC, or Redis).
- **Unencrypted HTTP Development**: The local prototype operates over plain HTTP and does not provide TLS encryption; traffic is unencrypted in transit.
- **2D Axial Slices Exclusively**: The underlying model was trained exclusively on pre-extracted 2D axial T1-weighted contrast-enhanced brain MRI slices. It was not trained on coronal or sagittal planes or 3D volumetric scans.
- **Closed-World Classification Constraints**:
  - The model has **three output classes**: Meningioma, Glioma, and Pituitary Tumor.
  - It has **no normal/healthy class** or non-neoplastic control category.
  - It has **no out-of-distribution (OOD) rejection mechanism**.
  - **Every accepted image receives one of the three class predictions**, because the final softmax layer forces class probabilities to sum to 1.0.
  - **Confidence values are not reliable measures of diagnostic certainty on unfamiliar inputs**: Unfamiliar inputs (non-brain images, healthy brain scans, unrepresented pathologies, or scans with non-axial orientation) will still be mapped to one of the three tumor classes, and softmax confidence scores cannot be interpreted as clinical confirmation.

