# SYSTEM_ARCHITECTURE.md — NeuroScan AI

## 1. High-Level Architecture Diagram

```
+-----------------------------------------------------------------------------------+
|                                 REACT FRONTEND                                    |
|              (Tailwind CSS, Drag-and-Drop Uploader, Result Dashboard)             |
+-----------------------------------------+-----------------------------------------+
                                          |
                              HTTP / REST (JSON + Image)
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                                  FASTAPI BACKEND                                  |
|         - Image Validation & Preprocessing (Resize, Normalization, Tensor)        |
|         - PyTorch Inference Engine (ResNet50 + Trained Weights)                   |
|         - Grad-CAM Generator (Class Activation Mapping)                           |
+-----------------------------------------+-----------------------------------------+
                                          |
                                    Model Inference
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                            PYTORCH DEEP LEARNING MODEL                            |
|             ResNet50 Backbone (Pretrained) + Custom Classification Head           |
|                          Classes: Meningioma, Glioma, Pituitary                   |
+-----------------------------------------------------------------------------------+
```

---

## 2. Component Breakdown

### A. Frontend (React + Tailwind CSS)
- **Role**: User interface for uploading brain MRI scans and inspecting diagnostic assistance outputs.
- **Key Features**:
  - Drag-and-drop file upload zone supporting DICOM/PNG/JPG.
  - Real-time preview of the uploaded MRI scan.
  - Prediction card displaying the predicted tumor class and confidence probability score.
  - Side-by-side or overlay visualization of the original MRI and the Grad-CAM heatmap.
  - Disclaimer banner emphasizing educational prototype nature.

### B. Backend API (FastAPI)
- **Role**: Serves HTTP endpoints, processes incoming images, executes inference, and generates Grad-CAM heatmaps.
- **Endpoints**:
  - `GET /health`: Service health check.
  - `POST /predict`: Accepts an image file, runs preprocessing, executes model inference, computes Grad-CAM, and returns JSON containing probabilities and base64-encoded heatmap visualization.
- **Why FastAPI**: High performance (async support), automatic Swagger documentation (`/docs`), robust input validation via Pydantic.

### C. ML Inference & Explainable AI (PyTorch + Grad-CAM)
- **Role**: Core intelligence engine.
- **Architecture**: ResNet50 pretrained on ImageNet, adapted for 3-class classification (`num_classes=3`).
- **Explainability (Grad-CAM)**: Captures gradients flowing into the final convolutional layer (`layer4`), computes weighted feature maps, and generates a heatmap highlighting regions that influenced the model's decision.

---

## 3. Data Flow

1. **User Action**: User uploads an MRI scan image via the React frontend.
2. **Transmission**: Frontend sends a `multipart/form-data` POST request to FastAPI (`/predict`).
3. **Preprocessing**: FastAPI backend receives the image, converts to RGB, resizes to `224x224`, normalizes using ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), and converts to a PyTorch tensor.
4. **Inference**: Tensor is passed to the loaded ResNet50 model (running on GPU if available, optimized for RTX 3050). Softmax probabilities are calculated for the 3 classes.
5. **Grad-CAM Execution**: Forward and backward passes extract activation maps from `layer4`, producing a colorized heatmap overlaid on the original image.
6. **Response**: Backend returns JSON payload containing predicted label, confidence scores for all classes, and the Grad-CAM visualization.
7. **Rendering**: React frontend parses the JSON and renders the results and visual heatmap to the user.
