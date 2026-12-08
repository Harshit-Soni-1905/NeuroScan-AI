# DATASET_REPORT.md — NeuroScan AI Dataset Engineering & EDA

## 1. Dataset Overview & Source Verification
The complete dataset contains 3,064 pre-extracted 2D axial T1-weighted contrast-enhanced brain MRI images from 233 patients, partitioned into training, validation, and held-out test sets using patient-level separation.
- **Source**: Jun Cheng et al. Brain Tumor Dataset via Figshare (Article ID: `1512427`).
- **Modality**: Pre-extracted 2D axial T1-weighted contrast-enhanced brain MRI scans.
- **Total Files**: 3,064 individual MATLAB (`.mat`) files across 233 unique patients.
- **Orientation**: 2D axial slices exclusively. The model is trained strictly on pre-extracted 2D axial slices; no coronal or sagittal images are present or used.
- **Classes**:
  1. **Meningioma** (Label 1): 708 images
  2. **Glioma** (Label 2): 1,426 images
  3. **Pituitary Tumor** (Label 3): 930 images

---

## 2. Technical Discovery: MATLAB v7.3 HDF5 Format
During initial parsing, `scipy.io.loadmat` raised an exception indicating that the Figshare `.mat` files are saved in MATLAB v7.3 format. MATLAB v7.3 uses **HDF5 storage**.
- We integrated `h5py` into our virtual environment and updated `src/data/mat_parser.py` to support both HDF5 v7.3 and legacy MAT formats.
- Extracted fields:
  - `cjdata.image`: 2D slice array (transposed from MATLAB column-major to Python row-major).
  - `cjdata.label`: Integer (1, 2, 3).
  - `cjdata.PID`: Patient identifier string.
  - `cjdata.tumorMask`: 2D binary segmentation mask.
  - `cjdata.tumorBorder`: Contour boundary coordinate vector.

---

## 3. Dataset Parsing & Manifest Statistics (`data/processed/manifest.csv`)
- **Total Files Parsed**: 3,064 / 3,064 (100.0% success rate, 0 failed/corrupted files).
- **Unique Patients**: 233 patients.
- **Patient Distribution by Primary Class**:
  - Glioma: 89 patients
  - Meningioma: 82 patients
  - Pituitary: 62 patients
- **Image Resolution**: 512x512 pixels (some 256x256).
- **Pixel Intensity Range & Characteristics**: 0.00 to 12,728.00 (raw MRI intensity values, mean: 467.39). MRI pixel intensities are arbitrary, generally unitless signal values influenced by acquisition parameters, scanner characteristics, and reconstruction. They are not calibrated physical measurements and are not Hounsfield Units (HU).
- **Missing Values**: 0 across all columns.

---

## 4. Patient-Level Splitting & Leakage Prevention (`data/processed/splits.json`)
To eliminate patient-level data leakage, images are strictly partitioned by patient ID:
- **Train Set**: 163 patients (2,152 images, ~70.2%)
- **Validation Set**: 35 patients (438 images, ~14.3%)
- **Test Set**: 35 patients (474 images, ~15.5%)

### Leakage Verification:
- Train ∩ Validation: **0 patients**
- Train ∩ Test: **0 patients**
- Validation ∩ Test: **0 patients**
- Result: **Zero data leakage guaranteed.**

### Test Split Isolation & Metadata Inspection
There is a fundamental engineering distinction between:
1. **Inspecting Split Metadata**: Reading partition metadata (`splits.json`, `manifest.csv`) during automated tests (such as `test_patient_level_split_zero_leakage` and `test_compute_manifest_hash_validity`) to mathematically and cryptographically prove zero patient overlap between train, validation, and test splits.
2. **Model Inference / Evaluation**: Executing forward passes or calculating classification loss and metrics on held-out test image tensors.

Automated unit tests inspect test split metadata to verify partitioning integrity, but held-out test image tensors are never loaded for model inference or evaluation during standard development, recovery runs, or audits. Zero held-out test image inference or evaluation was performed during Stage 8.5.

---

## 5. Visual Reports Generated (`docs/images/`)
All 6 visual inspection charts were generated and saved:
1. `1_sample_mri_classes.png`: Representative MRI scans from Meningioma, Glioma, and Pituitary classes.
2. `2_mri_tumor_masks.png`: MRI scans with red tumor segmentation masks overlaid.
3. `3_tumor_boundary_overlays.png`: Cyan boundary polygon outlines highlighting tumor contours.
4. `4_class_distribution.png`: Bar charts displaying both image counts and patient counts per class.
5. `5_image_dimension_distribution.png`: Scatter plot confirming image height vs width distributions.
6. `6_pixel_intensity_distribution.png`: Histogram illustrating raw pixel intensity distributions.

---

## 6. Test Suite Status (`tests/test_dataset.py`)
- Unit tests: 6 passed in 1.86s
- Label mapping: PASSED
- Valid MAT parser: PASSED
- Missing file handling: PASSED
- Corrupted file handling: PASSED
- Zero leakage assertion: PASSED
- Split reproducibility: PASSED

---

## 7. Dataset & Closed-World Limitations
- **2D Axial Slices vs 3D Volumes**: The dataset consists exclusively of pre-extracted 2D axial slices rather than native 3D volumetric MRI scans (DICOM/NIfTI) or multi-planar coronal/sagittal acquisitions. While 3D CNNs capture volumetric depth across planes, 2D ResNet50 transfer learning operates strictly on 2D axial inputs.
- **Closed-World Classification Constraints**:
  - The model has **three output classes**: Meningioma, Glioma, and Pituitary Tumor.
  - It has **no normal/healthy class** or non-neoplastic control category.
  - It has **no out-of-distribution (OOD) rejection mechanism**.
  - **Every accepted image receives one of the three class predictions**, because the final softmax layer forces class probabilities to sum to 1.0.
  - **Confidence values are not reliable measures of diagnostic certainty on unfamiliar inputs**: An image outside the training domain (e.g., non-brain image, healthy brain scan, unrepresented tumor subtype, or scan with non-axial orientation) will still be assigned one of the three tumor classes, and its softmax confidence score cannot be interpreted as clinical confirmation.

