"""
NeuroScan AI - Model Training Runner
Executes Phase A (10 epochs, frozen backbone) + Phase B (5 epochs, layer4 fine-tuning)
Logs output to console and reports/training.log.
"""

import sys
import io
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.training.trainer import run_complete_training_pipeline

class DualLogger:
    """Tees stdout to both terminal and a log file."""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

def main():
    log_path = BASE_DIR / "reports" / "training.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    sys.stdout = DualLogger(log_path)

    config = {
        "num_epochs": 10,
        "phase_b_epochs": 5,
        "learning_rate": 3e-4,
        "phase_b_lr": 1e-4,
        "weight_decay": 1e-4,
        "batch_size": 4,
        "use_class_weights": True,
        "mixed_precision": True,
        "lr_step_size": 10,
        "lr_gamma": 0.1,
        "run_phase_b": True,
        "random_seed": 42,
        "device": "cuda"
    }

    model, metrics = run_complete_training_pipeline(config)

if __name__ == "__main__":
    main()
