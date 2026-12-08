# DATASET_RESEARCH.md — Jun Cheng Figshare Brain Tumor Dataset

## 1. Overview of the Dataset
The dataset selected for NeuroScan AI is the benchmark **Brain Tumor Dataset** published by Jun Cheng et al. via Figshare. It is widely used in medical imaging machine learning literature for evaluating brain tumor classification algorithms.

The complete dataset contains 3,064 pre-extracted 2D axial T1-weighted contrast-enhanced MRI images from 233 patients, partitioned into training, validation, and held-out test sets using patient-level separation.

- **Source**: Figshare (Dataset ID: 1512427)
- **Modality**: Pre-extracted 2D Axial T1-weighted Contrast-Enhanced Brain MRI Scans
- **Total Images**: 3,064 pre-extracted 2D axial T1-weighted contrast-enhanced MRI images across 233 distinct patients.

---

## 2. Classification Classes
The dataset categorizes brain tumors into three primary types:
1. **Meningioma** (708 images): Tumors that arise from the meninges — the membranes surrounding the brain and spinal cord.
2. **Glioma** (1,426 images): Tumors that occur in the brain and spinal cord (most common malignant brain tumor category in this dataset).
3. **Pituitary Tumor** (930 images): Tumors that develop in the pituitary gland.

---

## 3. Structure and Format (.mat Files)
Unlike standard image folders (`.jpg` or `.png`), the Figshare dataset is distributed as MATLAB `.mat` files (one file per patient or image structure). 

Each `.mat` file contains a struct with the following fields:
- `image`: The 2D numpy array representing the MRI slice.
- `label`: Class label (1 for meningioma, 2 for glioma, 3 for pituitary tumor).
- `patientid`: Unique alphanumeric string identifying the patient.
- `tumorBorder`: Coordinates/polygon outlining the tumor boundary.
- `tumorMask`: Binary mask array where pixels inside the tumor boundary are 1 and outside are 0.

### Parsing Strategy
We must write a custom Python script using `scipy.io.loadmat` to iterate through the `.mat` files, extract the image array, label, and patient ID, and save them into a structured directory or an efficient `.csv`/`.h5` indexing format for PyTorch dataset loading.

---

## 4. Critical Challenge: Patient-Level Data Leakage

### The Problem
In medical imaging datasets, a single patient often contributes multiple MRI slices (e.g., sequential axial cuts across the volume). 
- If images from **Patient A** are randomly shuffled into both the Training set and the Validation/Test set, the model will learn patient-specific anatomical features (skull shape, tissue texture, scanner artifacts) rather than generalized tumor characteristics.
- This results in **artificially inflated validation/test accuracies (often >98%)** that fail catastrophically in clinical deployment on unseen patients.

### The Solution: Patient-Aware Splitting
We must split the dataset at the **Patient ID level**, NOT the image level:
1. Extract unique `patientid` strings across the entire dataset.
2. Split the list of patient IDs into Train (70%), Validation (15%), and Test (15%) sets.
3. Assign all MRI slices belonging to a specific patient strictly to that patient's designated split.

### Test Split Isolation & Metadata Inspection
There is a fundamental engineering distinction between:
1. **Inspecting Split Metadata**: Reading partition metadata (`splits.json`, `manifest.csv`) during automated tests (such as `test_patient_level_split_zero_leakage`) to mathematically and cryptographically prove zero patient overlap between train, validation, and test splits.
2. **Model Inference / Evaluation**: Executing forward passes or calculating classification loss and metrics on held-out test image tensors.

Automated unit tests inspect test split metadata to verify partitioning integrity, but held-out test image tensors are never loaded for model inference or evaluation during standard development, recovery runs, or audits.

---

## 5. Dataset & Closed-World Limitations
- **2D Axial Slices vs 3D Volumes**: The dataset consists exclusively of pre-extracted 2D axial slices rather than native 3D volumetric MRI scans (DICOM/NIfTI) or multi-planar coronal/sagittal acquisitions. While 3D CNNs capture volumetric depth across planes, 2D ResNet50 transfer learning operates strictly on 2D axial inputs.
- **Closed-World Classification Constraints**:
  - The model has **three output classes**: Meningioma, Glioma, and Pituitary Tumor.
  - It has **no normal/healthy class** or non-neoplastic control category.
  - It has **no out-of-distribution (OOD) rejection mechanism**.
  - **Every accepted image receives one of the three class predictions**, because the final softmax layer forces class probabilities to sum to 1.0.
  - **Confidence values are not reliable measures of diagnostic certainty on unfamiliar inputs**: An image outside the training domain (e.g., non-brain image, healthy brain scan, unrepresented tumor subtype, or scan with non-axial orientation) will still be assigned one of the three tumor classes, and its softmax confidence score cannot be interpreted as clinical confirmation.
- **Class Imbalance**: Gliomas (~1.4k) outnumber meningiomas (~708). Evaluation metrics must be monitored closely using macro F1-score and confusion matrices alongside accuracy.
- **Intensity & Contrast Variations**: Scans originate from different scanners with varying contrast settings. Pixel intensities are arbitrary scanner signal units rather than calibrated physical measurements (not Hounsfield Units). Normalization and standardization are essential.
