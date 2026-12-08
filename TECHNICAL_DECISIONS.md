# TECHNICAL_DECISIONS.md — NeuroScan AI

## 1. Technology Stack Selection

### A. Python & PyTorch
- **Why**: PyTorch is the industry standard for deep learning research and production. It provides intuitive tensor manipulation, dynamic computation graphs, and seamless integration with torchvision pretrained models.
- **Alternative Considered**: TensorFlow/Keras. PyTorch was chosen for its Pythonic debugging, superior ecosystem in academic and research literature, and robust support for custom gradient hooks (essential for Grad-CAM).

### B. ResNet50 (Transfer Learning)
- **Why**: ResNet50 offers an optimal balance between feature representation capacity and computational efficiency. Using weights pretrained on ImageNet allows the model to leverage low-level edge and texture detectors without training from scratch.
- **Hardware Alignment**: ResNet50 with input image size `224x224` fits comfortably within the 4GB VRAM constraint of the NVIDIA RTX 3050 when using batch sizes of 16 or 32 with mixed precision (`torch.cuda.amp`).

### C. OpenCV and Pillow (PIL)
- **Why**: Industry-standard libraries for image loading, resizing, conversion, and matrix operations. OpenCV is heavily optimized for fast image manipulation and drawing Grad-CAM heatmaps onto base MRI scans.

### D. Grad-CAM (Explainable AI)
- **Why**: Gradient-weighted Class Activation Mapping (Grad-CAM) uses the gradients of any target concept flowing into the final convolutional layer to produce a coarse localization map highlighting important regions in the image. It builds trust and verifies whether the model is focusing on the tumor rather than artifacts.

### E. FastAPI
- **Why**: Extremely fast (high performance on par with NodeJS), asynchronous capability, automatic interactive API documentation (`/docs`), and robust data validation via Pydantic. Perfect for serving PyTorch model inference.

### F. React & Tailwind CSS
- **Why**: React provides a component-driven, responsive UI framework. Tailwind CSS enables rapid, modern, utility-first styling without writing verbose custom CSS files.

---

## 2. Hardware Optimization Strategy (NVIDIA RTX 3050 4GB VRAM)
To ensure smooth training and inference on a 4GB VRAM GPU:
1. **Batch Size Tuning**: Set training batch size to `16` or `32` to prevent Out-Of-Memory (OOM) errors.
2. **Mixed Precision Training**: Utilize PyTorch's native `torch.cuda.amp` (Automatic Mixed Precision) to reduce memory bandwidth and VRAM usage while maintaining numerical stability.
3. **Freezing Backbone Layers**: Freeze early residual blocks of ResNet50 during initial fine-tuning epochs to minimize gradient memory overhead, training only the final residual block (`layer4`) and classification head.
4. **Data Loader Workers**: Set `num_workers=2` or `4` with pinned memory (`pin_memory=True`) to efficiently load batches from disk without CPU bottlenecks.
