# MODEL_ARCHITECTURE.md — NeuroScan AI

## 1. Overview
NeuroScan AI uses a **ResNet50** deep convolutional neural network pretrained on the ImageNet dataset. It is adapted for 3-class brain tumor classification (Meningioma, Glioma, Pituitary) using transfer learning.

---

## 2. ResNet50 Architecture

### 2.1 Backbone
The ResNet50 backbone consists of:
- **Conv1**: 7x7 convolution (64 channels, stride 2)
- **MaxPool**: 3x3 max pooling (stride 2)
- **Layer1**: 3 residual blocks (64, 64, 256 channels)
- **Layer2**: 4 residual blocks (128, 128, 512 channels)
- **Layer3**: 6 residual blocks (256, 256, 1024 channels)
- **Layer4**: 3 residual blocks (512, 512, 2048 channels)
- **AvgPool**: Global average pooling (7x7)
- **FC**: Classification head (2048 -> 3 classes)

### 2.2 Classification Head
The final fully connected layer is replaced:
- Original: `nn.Linear(2048, 1000)` (ImageNet classes)
- Modified: `nn.Linear(2048, 3)` (Brain tumor classes)

### 2.3 Pretrained Weights
- Source: torchvision `ResNet50_Weights.IMAGENET1K_V1`
- Early layers (Conv1, Layer1, Layer2, Layer3) are frozen during Phase A
- Layer4 is optionally unfrozen during Phase B for fine-tuning

---

## 3. Data Preprocessing

### 3.1 Image Loading
- Raw grayscale MRI scans are loaded from lossless `.npy` files
- Min-max normalization scales pixel values to [0.0, 1.0]
- Single-channel grayscale is converted to 3-channel tensor (stacked 3 times)

### 3.2 Transforms
**Training:**
- Resize to 224x224
- Random horizontal flip (p=0.5)
- Random rotation (-8° to 8°)
- ImageNet normalization: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]

**Validation/Test:**
- Resize to 224x224
- ImageNet normalization only (no augmentation)

---

## 4. Training Strategy

### 4.1 Phase A: Frozen Backbone
- ResNet50 backbone is frozen (only classification head is trainable)
- AdamW optimizer with learning rate 3e-4
- CrossEntropyLoss with class weights (calculated from training split only)
- StepLR scheduler (decay by 0.1 every 10 epochs)
- Mixed precision training using `torch.cuda.amp`

### 4.2 Phase B: Fine-tuning layer4
- layer4 and classification head are unfrozen
- Lower learning rate (1e-4) for stable fine-tuning
- Same optimizer, scheduler, and loss function

### 4.3 Class Weights
- Calculated from training split only (inverse frequency weighting)
- Prevents model bias toward majority classes (Glioma: 1,426 images)

---

## 5. Hardware Optimization (RTX 3050 4GB VRAM)
- Batch size: 4
- Mixed precision: `torch.cuda.amp.GradScaler`
- Pin memory: True
- num_workers: 2 (Windows-compatible)
- Gradient accumulation: Configurable if needed

---

## 6. Checkpointing
- `checkpoints/latest_checkpoint.pth`: Latest training checkpoint
- `checkpoints/best_model.pth`: Best model based on validation F1-score
- Includes optimizer state, scheduler state, epoch, and config

---

## 7. Label Mapping
| Raw Label | Class Index | Class Name |
|-----------|-------------|------------|
| 1 | 0 | Meningioma |
| 2 | 1 | Glioma |
| 3 | 2 | Pituitary |