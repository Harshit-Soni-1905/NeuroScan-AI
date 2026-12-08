"""
NeuroScan AI - Training Metrics and Visualization
Tracks training/validation loss and accuracy, computes classification metrics,
and generates loss and accuracy curve plots under docs/images/.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DOCS_IMG_DIR = BASE_DIR / "docs" / "images"
REPORTS_DIR = BASE_DIR / "reports"
DOCS_IMG_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

class MetricsTracker:
    """
    Tracks training and validation metrics across epochs.
    """
    def __init__(self):
        self.history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "val_precision": [],
            "val_recall": [],
            "val_f1": []
        }

    def update(self, epoch, train_loss, val_loss, train_acc, val_acc, val_precision, val_recall, val_f1):
        self.history["epoch"].append(epoch)
        self.history["train_loss"].append(train_loss)
        self.history["val_loss"].append(val_loss)
        self.history["train_acc"].append(train_acc)
        self.history["val_acc"].append(val_acc)
        self.history["val_precision"].append(val_precision)
        self.history["val_recall"].append(val_recall)
        self.history["val_f1"].append(val_f1)

    def to_dataframe(self):
        return pd.DataFrame(self.history)

    def save_history(self, path=None):
        path = Path(path) if path else REPORTS_DIR / "training_history.csv"
        self.to_dataframe().to_csv(path, index=False)
        print(f"Training history saved to {path}")

    def plot_curves(self):
        """
        Generates and saves training/validation loss and accuracy curves.
        """
        df = self.to_dataframe()
        epochs = df["epoch"]

        # Loss Curve Plot
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, df["train_loss"], label="Training Loss", color="#ef4444", marker="o")
        plt.plot(epochs, df["val_loss"], label="Validation Loss", color="#3b82f6", marker="o")
        plt.title("Training and Validation Loss Curves")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        loss_plot_path = DOCS_IMG_DIR / "training_validation_loss_curves.png"
        plt.savefig(loss_plot_path, dpi=200)
        plt.close()

        # Accuracy Curve Plot
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, df["train_acc"], label="Training Accuracy", color="#10b981", marker="o")
        plt.plot(epochs, df["val_acc"], label="Validation Accuracy", color="#8b5cf6", marker="o")
        plt.title("Training and Validation Accuracy Curves")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        acc_plot_path = DOCS_IMG_DIR / "training_validation_accuracy_curves.png"
        plt.savefig(acc_plot_path, dpi=200)
        plt.close()

        print(f"Loss and Accuracy curve plots saved to {DOCS_IMG_DIR}")


def compute_classification_metrics(y_true, y_pred, class_names=None):
    """
    Computes accuracy, precision, recall, F1-score, and confusion matrix.
    """
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    metrics = {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm
    }
    return metrics


def print_classification_report(metrics, class_names=None):
    """
    Prints a formatted classification report.
    """
    print("=" * 60)
    print("Classification Report")
    print("=" * 60)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f} (Macro)")
    print(f"Recall:    {metrics['recall']:.4f} (Macro)")
    print(f"F1-Score:  {metrics['f1_score']:.4f} (Macro)")
    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])
    print("=" * 60)