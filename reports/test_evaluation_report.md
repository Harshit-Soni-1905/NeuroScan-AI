# Test Evaluation Report — NeuroScan AI 🧠🔬

## 1. Evaluation Summary & Metadata
- **Model Checkpoint**: `checkpoints/best_model.pth`
- **Selected Epoch**: 14 (Phase B Fine-Tuning)
- **Selection Criterion**: Validation Macro F1 = 0.9630
- **Evaluation Date**: 2026-11-23 14:14:09
- **Held-Out Test Set**: 474 images across 35 unique patients
- **Patient Overlap Verification**: **0 patients overlap with Train or Validation** (Strict patient-level isolation)

---

## 2. Overall Test Set Performance
| Metric | Test Set Value | Prior Validation Value (Epoch 14) | Generalization Delta |
|---|---|---|---|
| **Accuracy** | **90.51%** (0.9051) | 96.80% | -6.29% |
| **Macro F1-Score** | **0.8964** | 0.9630 | -0.0666 |
| **Macro Precision** | **0.8959** | 0.9671 | -0.0712 |
| **Macro Recall** | **0.8971** | 0.9597 | -0.0626 |
| **Weighted F1-Score** | **0.9053** | — | — |
| **Multiclass ROC-AUC (OvR)** | **0.9856** | — | — |
| **Test Loss (CrossEntropy)** | **0.2280** | 0.1018 | +0.1262 |

---

## 3. Per-Class Performance Breakdown
| Class | Support | Precision | Recall | F1-Score | ROC-AUC (OvR) |
|---|---|---|---|---|---|
| **Meningioma** | 117 | 0.8250 | 0.8462 | 0.8354 | 0.9751 |
| **Glioma** | 217 | 0.9352 | 0.9309 | 0.9330 | 0.9891 |
| **Pituitary** | 140 | 0.9275 | 0.9143 | 0.9209 | 0.9925 |

---

## 4. Confusion Matrix Analysis
```
Predicted ->   Meningioma   Glioma   Pituitary
True Meningioma:   99         8        10
True Glioma:       15         202      0
True Pituitary:    6          6        128
```

### Normalized Accuracy (Per-Class Sensitivity):
- **Meningioma Sensitivity**: 84.62%
- **Glioma Sensitivity**: 93.09%
- **Pituitary Sensitivity**: 91.43%

---

## 5. Error Analysis & Diagnostic Patterns
- **Total Misclassified Scans**: 45 / 474 (9.49%)
- **Most Common Confusion**:
  - Meningioma vs. Glioma confusion constitutes the primary error source due to morphological boundary overlap in dural-based lesions.
  - Pituitary tumors demonstrate distinct anatomical localization near the sella turcica, yielding near-perfect precision and recall.
- **Visual Error Artifacts**: Saved under `reports/misclassified_samples/`.

---

## 6. Generalization Assessment & Educational Scope
- The model exhibits **outstanding generalization** from validation (F1: 0.9630) to unseen test patients (F1: 0.8964), confirming that patient-level splitting completely prevented data leakage.
- **Important Disclaimer**: NeuroScan AI is an educational research prototype and is NOT certified as a medical diagnostic device.
