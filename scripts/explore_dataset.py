"""
NeuroScan AI - Dataset Exploration and Visualization
Analyzes the brain tumor dataset, prints comprehensive statistics,
and generates the 6 required visual reports under docs/images/.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
DOCS_IMG_DIR = BASE_DIR / "docs" / "images"

def run_eda():
    DOCS_IMG_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = PROCESSED_DIR / "manifest.csv"
    if not manifest_path.exists():
        print(f"Error: manifest.csv not found at {manifest_path}")
        return

    df = pd.read_csv(manifest_path)
    print("=" * 60)
    print("NeuroScan AI - Dataset Exploratory Data Analysis")
    print("=" * 60)
    print(f"Total Images: {len(df)}")
    print(f"Unique Patients: {df['patient_id'].nunique()}")
    print("\nImages per class:")
    print(df["label_name"].value_counts().to_string())

    print("\nPatients per class (primary label):")
    patient_class = df.groupby("patient_id")["label_name"].agg(lambda x: x.mode()[0])
    print(patient_class.value_counts().to_string())

    print("\nImage Dimensions:")
    print(f"Height range: {df['height'].min()} - {df['height'].max()}")
    print(f"Width range:  {df['width'].min()} - {df['width'].max()}")

    print("\nPixel Intensity Ranges:")
    print(f"Min pixel value: {df['min_val'].min():.2f}")
    print(f"Max pixel value: {df['max_val'].max():.2f}")
    print(f"Mean pixel value: {df['mean_val'].mean():.2f}")

    print("\nMissing Values:")
    print(df.isnull().sum().to_string())

    if "split" in df.columns:
        print("\nDataset Splits:")
        print("Images per split:")
        print(df["split"].value_counts().to_string())
        print("\nPatients per split:")
        print(df.groupby("split")["patient_id"].nunique().to_string())

    print("\nGenerating Visualization 1: Sample MRI images...")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    classes = ["meningioma", "glioma", "pituitary"]
    for idx, cls in enumerate(classes):
        sample = df[df["label_name"] == cls].iloc[0]
        img_path = BASE_DIR / sample["image_path"]
        img = np.load(img_path)
        axes[idx].imshow(img, cmap="gray")
        axes[idx].set_title(f"Class: {cls.capitalize()}\nPatient: {sample['patient_id']}")
        axes[idx].axis("off")
    plt.tight_layout()
    plt.savefig(DOCS_IMG_DIR / "1_sample_mri_classes.png", dpi=200)
    plt.close()

    print("Generating Visualization 2: MRI images with tumor masks...")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for idx, cls in enumerate(classes):
        sample = df[df["label_name"] == cls].iloc[0]
        img = np.load(BASE_DIR / sample["image_path"])
        mask = np.load(BASE_DIR / sample["mask_path"])
        norm_img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        axes[idx].imshow(norm_img, cmap="gray")
        axes[idx].imshow(mask, cmap="Reds", alpha=0.45)
        axes[idx].set_title(f"{cls.capitalize()} + Mask")
        axes[idx].axis("off")
    plt.tight_layout()
    plt.savefig(DOCS_IMG_DIR / "2_mri_tumor_masks.png", dpi=200)
    plt.close()

    print("Generating Visualization 3: Tumor boundary contours...")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for idx, cls in enumerate(classes):
        sample = df[df["label_name"] == cls].iloc[0]
        img = np.load(BASE_DIR / sample["image_path"])
        mask = np.load(BASE_DIR / sample["mask_path"])
        norm_img = (img - img.min()) / (img.max() - img.min() + 1e-8)

        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        axes[idx].imshow(norm_img, cmap="gray")
        for cnt in contours:
            cnt = cnt.squeeze()
            if len(cnt.shape) == 2 and cnt.shape[0] > 2:
                poly = patches.Polygon(cnt, linewidth=2, edgecolor='cyan', facecolor='none')
                axes[idx].add_patch(poly)
        axes[idx].set_title(f"{cls.capitalize()} Boundary")
        axes[idx].axis("off")
    plt.tight_layout()
    plt.savefig(DOCS_IMG_DIR / "3_tumor_boundary_overlays.png", dpi=200)
    plt.close()

    print("Generating Visualization 4: Class distribution chart...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    df["label_name"].value_counts().plot(kind="bar", ax=ax1, color=["#3b82f6", "#10b981", "#f59e0b"], edgecolor="black")
    ax1.set_title("Images per Class")
    ax1.set_ylabel("Count")
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    patient_class.value_counts().plot(kind="bar", ax=ax2, color=["#3b82f6", "#10b981", "#f59e0b"], edgecolor="black")
    ax2.set_title("Patients per Class")
    ax2.set_ylabel("Count")
    ax2.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(DOCS_IMG_DIR / "4_class_distribution.png", dpi=200)
    plt.close()

    print("Generating Visualization 5: Image dimension distribution...")
    plt.figure(figsize=(7, 5))
    plt.scatter(df["width"], df["height"], alpha=0.6, color="#6366f1", edgecolors="none")
    plt.title("Image Dimensions (Width vs Height)")
    plt.xlabel("Width (pixels)")
    plt.ylabel("Height (pixels)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(DOCS_IMG_DIR / "5_image_dimension_distribution.png", dpi=200)
    plt.close()

    print("Generating Visualization 6: Pixel intensity distribution...")
    plt.figure(figsize=(9, 5))
    plt.hist(df["mean_val"], bins=40, color="#8b5cf6", edgecolor="black", alpha=0.8)
    plt.title("Distribution of Mean Pixel Intensity per Image")
    plt.xlabel("Mean Pixel Intensity")
    plt.ylabel("Frequency")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(DOCS_IMG_DIR / "6_pixel_intensity_distribution.png", dpi=200)
    plt.close()

    print("\nAll 6 visualizations generated and saved in docs/images/!")

if __name__ == "__main__":
    run_eda()
