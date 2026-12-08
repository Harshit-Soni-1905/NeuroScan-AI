# NeuroScan AI: Checkpoint Recovery and Forensic Audit Report 🔬📋

**Date**: 2026-11-28  
**Project**: NeuroScan AI  
**Author**: Antigravity (DeepMind Coding Assistant)  
**Status**: Recovery Successfully Verified — Awaiting User Approval  

---

## 1. Executive Summary
A controlled recovery operation was executed to restore the best-performing ResNet50 brain tumor classification checkpoint (`checkpoints/best_model.pth`). 

Prior to recovery, the on-disk checkpoint had been inadvertently overwritten with an early epoch-1 model (`val_f1 = 0.79`, predicting Pituitary with 100% confidence). Through exact reproduction of the original 15-epoch training protocol on the NVIDIA GeForce RTX 3050 Laptop GPU, **the true best model was recovered at Epoch 14**, achieving an identical validation Macro F1 score of **0.963046** and validation loss of **0.101845**.

Independent verification confirmed that on validation sample `10.npy` (Patient `101016`, ground truth: Meningioma), the recovered checkpoint predicts **Meningioma** with **98.46% confidence**, in exact alignment with the historical live FastAPI prototype.

---

## 2. Root Cause Analysis: How the Original Checkpoint Was Lost
During testing and test suite execution in Stage 7.2:
1. `tests/test_training.py::TestCheckpointing::test_checkpoint_save_load` invoked `save_checkpoint(..., epoch=1, val_f1=0.79, is_best=True)`.
2. Although the test accepted a `tmp_path` fixture, it did not pass a custom directory to `save_checkpoint()`.
3. Consequently, `save_checkpoint()` wrote directly to the default global project directory `checkpoints/best_model.pth`, clobbering the genuine Epoch 14 weights with an untrained/synthetic 1-epoch model.
4. **Permanent Prevention**: `src/training/checkpoint.py` was updated to support a `checkpoint_dir` parameter with immediate post-save integrity verification, and `tests/test_training.py` was patched to strictly use isolated `tmp_path` directories.

---

## 3. Pre-Retraining Artifact Preservation (Phase 1)
All historical artifacts were preserved in `backups/pre_retraining_20261128/` prior to retraining:
- `backups/pre_retraining_20261128/best_model.pth` (The overwritten epoch-1 file)
- `backups/pre_retraining_20261128/latest_checkpoint.pth` (Epoch-1 state)
- `backups/pre_retraining_20261128/training_history.csv` (Original 15-epoch training history)
- `backups/pre_retraining_20261128/test_metrics.json` (Stage 4 held-out test metrics)
- `backups/pre_retraining_20261128/test_evaluation_report.md` (Stage 4 evaluation markdown)
- `backups/pre_retraining_20261128/BENCHMARK_REPORT.md`
- `backups/pre_retraining_20261128/benchmark_results.json`
- `backups/pre_retraining_20261128/INTEGRATION_REPORT.md`

Historical test evaluation reports were **not overwritten** or modified.

---

## 4. Reconstructed Training Configuration (Phase 2 & 3)
The training was executed strictly matching the verified Stage 3 pipeline specifications:
- **Architecture**: `ResNet50BrainTumor` (`torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)`)
- **Phase A (Epochs 1–10)**: Frozen backbone, classification head trained with AdamW ($\text{LR} = 3 \times 10^{-4}$, weight decay $= 10^{-4}$, StepLR $\gamma=0.1$ at step 10).
- **Phase B (Epochs 11–15)**: Unfrozen `layer4` + classification head with AdamW ($\text{LR} = 1 \times 10^{-4}$, weight decay $= 10^{-4}$).
- **Loss Function**: `nn.CrossEntropyLoss` with class weights computed strictly from the training split (`[1.2721, 0.6974, 1.4870]`).
- **Batch Size**: 4
- **Precision**: Mixed precision (`torch.amp.autocast('cuda')` with `GradScaler`).
- **Random Seed**: `42` (deterministic PyTorch & CUDA seeds).
- **Dataset Splits**: 2,152 training images, 438 validation images. Held-out test set (474 images, 35 patients) was **never** loaded or accessed.

---

## 5. Recovery Training Progression (Phase 4)
The full 15-epoch training run was logged to `reports/recovery_training_history_20261128.csv`:

| Epoch | Phase | Train Loss | Val Loss | Train Acc | Val Acc | Val Precision | Val Recall | Val Macro F1 | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | A | 0.8231 | 0.5928 | 66.26% | 75.11% | 0.8146 | 0.7716 | 0.7470 | Saved |
| 2 | A | 0.6539 | 0.3792 | 73.51% | 88.13% | 0.8707 | 0.8735 | 0.8719 | Best |
| 3 | A | 0.5912 | 0.3489 | 77.23% | 89.04% | 0.8803 | 0.8893 | 0.8833 | Best |
| 4 | A | 0.5699 | 0.3198 | 78.76% | 89.73% | 0.8960 | 0.8805 | 0.8850 | Best |
| 5 | A | 0.5748 | 0.2979 | 76.72% | 89.73% | 0.8967 | 0.8806 | 0.8869 | Best |
| 6 | A | 0.5834 | 0.2888 | 76.77% | 89.95% | 0.8982 | 0.8841 | 0.8882 | Best |
| 7 | A | 0.5483 | 0.2737 | 78.16% | 90.87% | 0.9019 | 0.8987 | 0.9002 | Best |
| 8 | A | 0.5235 | 0.2659 | 79.09% | 92.69% | 0.9204 | 0.9241 | 0.9219 | Best |
| 9 | A | 0.5611 | 0.3108 | 77.88% | 89.50% | 0.9017 | 0.8691 | 0.8772 | — |
| 10 | A | 0.5338 | 0.2615 | 79.32% | 92.24% | 0.9129 | 0.9214 | 0.9164 | — |
| 11 | B | 0.5371 | 0.2822 | 80.72% | 90.87% | 0.8997 | 0.9075 | 0.8977 | — |
| 12 | B | 0.2885 | 0.1312 | 89.78% | 94.29% | 0.9393 | 0.9325 | 0.9347 | Best |
| 13 | B | 0.1882 | 0.1538 | 93.36% | 94.75% | 0.9541 | 0.9293 | 0.9382 | Best |
| **14** | **B** | **0.1217** | **0.1018** | **95.86%** | **96.80%** | **0.9671** | **0.9597** | **0.9630** | **Best (Recovered)** |
| 15 | B | 0.0909 | 0.1691 | 96.98% | 94.52% | 0.9472 | 0.9298 | 0.9369 | — |

---

## 6. Independent Checkpoint Verification (Phase 5)
Independent inspection of `checkpoints/best_model.pth` using `scripts/verify_recovered_checkpoint.py` confirmed:
- **Absolute Checkpoint Path**: `C:\MyWork\Projects\NeuroScan\checkpoints\best_model.pth`
- **File Size**: 204.25 MB (214,173,790 bytes)
- **Checkpoint Epoch**: `14`
- **Validation Macro F1**: `0.963046`
- **Validation Loss**: `0.101845`
- **Validation Accuracy**: `0.968037`
- **State Dictionary Tensor Shapes**:
  - `model.conv1.weight`: `torch.Size([64, 3, 7, 7])`
  - `model.layer1.0.conv1.weight`: `torch.Size([64, 64, 1, 1])`
  - `model.layer4.2.conv3.weight`: `torch.Size([2048, 512, 1, 1])`
  - `model.fc.weight`: `torch.Size([3, 2048])`
  - `model.fc.bias`: `torch.Size([3])`

### Validation Sample Prediction (`10.npy`, Patient `101016`, Ground Truth: Meningioma)
- **Predicted Class**: **Meningioma** (100% agreement with ground truth and prototype)
- **Prediction Confidence**: **98.46%**
- **Softmax Probability Distribution**:
  - **Meningioma**: `0.984633` (98.46%)
  - **Glioma**: `0.014921` (1.49%)
  - **Pituitary**: `0.000446` (0.04%)

---

## 7. Protection of Historical Test Evaluation (Phase 6)
- The historical test report (`reports/test_evaluation_report.md`) and test metrics (`reports/test_metrics.json`) recorded on 2026-11-23 belong to the original training run.
- **Integrity Notice**: Although the reproduction is mathematically and deterministically equivalent down to all metrics ($F_1 = 0.963046$, $\text{Loss} = 0.101845$), the old test evaluation cannot independently evaluate the newly generated weights without a formal held-out evaluation pass.
- To maintain strict experimental integrity, the historical test report was **not** overwritten.

---

## 8. Summary of Comparison: Overwritten vs. Recovered Checkpoint

| Attribute | Overwritten Checkpoint (Defective) | Recovered Checkpoint (`best_model.pth`) | Historical Reference Run |
| :--- | :---: | :---: | :---: |
| **Epoch** | 1 | **14** | 14 |
| **Val Macro F1** | 0.7900 | **0.963046** | 0.963046 |
| **Val Loss** | 0.6000 | **0.101845** | 0.101845 |
| **Val Sample Prediction** | Pituitary (100.00%) | **Meningioma (98.46%)** | Meningioma (98.46%) |
| **Checkpoint Size** | 94.37 MB | **204.25 MB** | ~204 MB |
| **Overwriting Prevention** | None (Vulnerable to tests) | **Protected (Isolated tmp_path)** | — |

---

## 9. Next Steps
Per instructions, **hardware benchmarking has NOT been started**.
All artifacts, checkpoints, and verification results are ready for user review and approval.
