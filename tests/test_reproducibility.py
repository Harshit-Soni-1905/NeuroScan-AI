"""
NeuroScan AI - Reproducibility & Deterministic Execution Test Suite
Tests global seeding consistency, cuDNN configurations, DataLoader batch ordering,
multiprocessing worker seeding, metadata extraction, and manifest hashing.

Stage 8.3: Reproducibility & Deterministic Execution
"""

import random
import numpy as np
import torch
import pytest
from pathlib import Path
import pandas as pd

from src.utils.reproducibility import (
    set_global_seed,
    seed_worker,
    compute_manifest_hash,
    get_reproducibility_metadata,
)
from src.data.dataloader import create_dataloaders


class TestGlobalSeeding:
    """Tests for consistent global random number generator seeding."""

    def test_set_global_seed_consistency(self):
        """Verify that identical seeds produce identical random sequences across random, numpy, and torch."""
        # Run 1
        set_global_seed(seed=42, deterministic=True)
        r1 = random.random()
        n1 = np.random.rand()
        t1 = torch.rand(1).item()

        # Run 2 with same seed
        set_global_seed(seed=42, deterministic=True)
        r2 = random.random()
        n2 = np.random.rand()
        t2 = torch.rand(1).item()

        assert r1 == r2, f"Python random mismatch: {r1} != {r2}"
        assert n1 == n2, f"NumPy random mismatch: {n1} != {n2}"
        assert t1 == t2, f"PyTorch CPU random mismatch: {t1} != {t2}"

    def test_cuda_seed_consistency(self):
        """Verify CUDA seeding if GPU is available."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available, skipping CUDA seeding test.")

        set_global_seed(seed=123, deterministic=True)
        t1 = torch.empty((2, 2), device="cuda").uniform_().cpu().numpy()

        set_global_seed(seed=123, deterministic=True)
        t2 = torch.empty((2, 2), device="cuda").uniform_().cpu().numpy()

        np.testing.assert_array_equal(t1, t2, err_msg="PyTorch CUDA random mismatch between seeded runs.")


class TestDeterministicConfiguration:
    """Tests for cuDNN and deterministic algorithm flags."""

    def test_cudnn_determinism_flags(self):
        """Verify cuDNN deterministic and benchmark flags are correctly set."""
        set_global_seed(seed=42, deterministic=True)
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False

        set_global_seed(seed=42, deterministic=False)
        assert torch.backends.cudnn.deterministic is False
        assert torch.backends.cudnn.benchmark is True

        # Restore default for subsequent tests
        set_global_seed(seed=42, deterministic=True)


class TestDataLoaderReproducibility:
    """Tests for DataLoader reproducibility, batch ordering, and worker seeding."""

    def test_dataloader_batch_sequence_identity(self):
        """Verify two DataLoaders created with the same seed produce identical batch label and sample sequences."""
        # Run 1: Collect batches from train and validation loaders
        set_global_seed(42)
        train_loader_1, val_loader_1, _ = create_dataloaders(batch_size=8, num_workers=0, seed=42)
        train_batches_1 = []
        for i, (inputs, labels) in enumerate(train_loader_1):
            if i >= 3:
                break
            train_batches_1.append((inputs, labels))

        val_batches_1 = []
        for i, (inputs, labels) in enumerate(val_loader_1):
            if i >= 3:
                break
            val_batches_1.append((inputs, labels))

        # Run 2: Re-seed and collect batches from newly initialized loaders
        set_global_seed(42)
        train_loader_2, val_loader_2, _ = create_dataloaders(batch_size=8, num_workers=0, seed=42)
        train_batches_2 = []
        for i, (inputs, labels) in enumerate(train_loader_2):
            if i >= 3:
                break
            train_batches_2.append((inputs, labels))

        val_batches_2 = []
        for i, (inputs, labels) in enumerate(val_loader_2):
            if i >= 3:
                break
            val_batches_2.append((inputs, labels))

        # Assert identical tensors for training (shuffled + augmented)
        for (in_1, lbl_1), (in_2, lbl_2) in zip(train_batches_1, train_batches_2):
            assert torch.equal(in_1, in_2), "Train DataLoader batch inputs differ between identical seeds."
            assert torch.equal(lbl_1, lbl_2), "Train DataLoader batch labels differ between identical seeds."

        # Assert identical tensors for validation (deterministic eval transforms)
        for (in_1, lbl_1), (in_2, lbl_2) in zip(val_batches_1, val_batches_2):
            assert torch.equal(in_1, in_2), "Validation DataLoader batch inputs differ between identical seeds."
            assert torch.equal(lbl_1, lbl_2), "Validation DataLoader batch labels differ between identical seeds."

    def test_dataloader_different_seeds_produce_different_sequences(self):
        """Verify DataLoaders created with different seeds produce distinct batch sequences."""
        set_global_seed(42)
        loader_a, _, _ = create_dataloaders(batch_size=8, num_workers=0, seed=42)
        set_global_seed(999)
        loader_b, _, _ = create_dataloaders(batch_size=8, num_workers=0, seed=999)

        _, labels_a = next(iter(loader_a))
        _, labels_b = next(iter(loader_b))

        # With 8 random items from 2152 items, order will differ between seeds 42 and 999
        # Check label sequence or at least one non-match across multiple batches
        all_labels_a = []
        all_labels_b = []
        iter_a = iter(loader_a)
        iter_b = iter(loader_b)
        for _ in range(5):
            _, la = next(iter_a)
            _, lb = next(iter_b)
            all_labels_a.append(la)
            all_labels_b.append(lb)

        tensor_a = torch.cat(all_labels_a)
        tensor_b = torch.cat(all_labels_b)
        assert not torch.equal(tensor_a, tensor_b), "Different seeds should produce different sample orderings."

    def test_seed_worker_execution(self):
        """Verify worker_init_fn initializes worker RNGs correctly."""
        # Test worker_id = 0
        torch.manual_seed(42)
        seed_worker(0)
        r_val1 = random.random()
        np_val1 = np.random.rand()

        torch.manual_seed(42)
        seed_worker(0)
        r_val2 = random.random()
        np_val2 = np.random.rand()

        assert r_val1 == r_val2
        assert np_val1 == np_val2


class TestMetadataAndHashing:
    """Tests for reproducibility metadata capture and manifest SHA-256 calculation."""

    def test_get_reproducibility_metadata_structure(self):
        """Verify all expected metadata fields are present and correctly typed."""
        meta = get_reproducibility_metadata(seed=42, deterministic=True)

        expected_keys = [
            "random_seed",
            "deterministic_mode",
            "deterministic_algorithms_enabled",
            "cudnn_deterministic",
            "cudnn_benchmark",
            "cublas_workspace_config",
            "pytorch_version",
            "torchvision_version",
            "python_version",
            "platform",
            "cuda_available",
            "cuda_version",
            "cudnn_version",
            "gpu_model",
            "gpu_count",
            "manifest_sha256",
        ]

        for key in expected_keys:
            assert key in meta, f"Missing key in reproducibility metadata: {key}"

        assert meta["random_seed"] == 42
        assert meta["deterministic_mode"] is True
        assert isinstance(meta["pytorch_version"], str)
        assert isinstance(meta["platform"], str)

    def test_compute_manifest_hash_validity(self):
        """Verify manifest SHA-256 checksum returns a valid 64-character hex digest."""
        manifest_path = Path("C:/MyWork/Projects/NeuroScan/data/processed/manifest.csv")
        if not manifest_path.exists():
            pytest.skip("Manifest file not found.")

        digest = compute_manifest_hash(manifest_path)
        assert digest is not None
        assert isinstance(digest, str)
        assert len(digest) == 64
        # Verify hex format
        int(digest, 16)


class TestRecoveryRunnerIntegration:
    """Mock-based integration tests verifying recovery training entry point seeding sequence."""

    def test_recovery_runner_triggers_seeding_before_initialization(self):
        """Verify that scripts/run_recovery_training.py calls set_global_seed before model and DataLoader creation."""
        from unittest.mock import patch, MagicMock

        call_order = []

        def mock_seed(seed, deterministic=True):
            call_order.append(("set_global_seed", seed, deterministic))

        def mock_dataloaders(*args, **kwargs):
            call_order.append(("create_dataloaders", kwargs))
            return MagicMock(), MagicMock(), MagicMock()

        def mock_build_model(*args, **kwargs):
            call_order.append(("build_resnet50", kwargs))
            mock_m = MagicMock()
            mock_m.to.return_value = mock_m
            return mock_m

        def mock_phase_a(*args, **kwargs):
            call_order.append(("run_training_phase_a",))
            return MagicMock(), MagicMock(), 0.95, 10

        def mock_phase_b(*args, **kwargs):
            call_order.append(("run_training_phase_b",))
            return MagicMock(), MagicMock(), 0.96

        with patch("scripts.run_recovery_training.set_global_seed", side_effect=mock_seed), \
             patch("scripts.run_recovery_training.create_dataloaders", side_effect=mock_dataloaders), \
             patch("scripts.run_recovery_training.build_resnet50", side_effect=mock_build_model), \
             patch("scripts.run_recovery_training.run_training_phase_a", side_effect=mock_phase_a), \
             patch("scripts.run_recovery_training.run_training_phase_b", side_effect=mock_phase_b), \
             patch("scripts.run_recovery_training.MetricsTracker"), \
             patch("pathlib.Path.mkdir"):

            from scripts.run_recovery_training import run_recovery_training
            model, metrics = run_recovery_training()

        # 1. Verify set_global_seed was called with configured seed and deterministic=True
        assert any(c[0] == "set_global_seed" for c in call_order)
        seed_call = [c for c in call_order if c[0] == "set_global_seed"][0]
        assert seed_call[1] == 42  # seed
        assert seed_call[2] is True  # deterministic

        # 2. Verify set_global_seed occurred BEFORE create_dataloaders and build_resnet50
        seed_idx = [i for i, c in enumerate(call_order) if c[0] == "set_global_seed"][0]
        dl_idx = [i for i, c in enumerate(call_order) if c[0] == "create_dataloaders"][0]
        model_idx = [i for i, c in enumerate(call_order) if c[0] == "build_resnet50"][0]

        assert seed_idx < dl_idx, "set_global_seed must be called before create_dataloaders"
        assert seed_idx < model_idx, "set_global_seed must be called before build_resnet50"

        # 3. Verify seed was passed explicitly to create_dataloaders
        dl_call = [c for c in call_order if c[0] == "create_dataloaders"][0]
        assert dl_call[1].get("seed") == 42

    def test_recovery_runner_ast_seeding_structure(self):
        """Statically inspect scripts/run_recovery_training.py AST to verify set_global_seed precedes model & loader calls."""
        import ast

        runner_path = Path("C:/MyWork/Projects/NeuroScan/scripts/run_recovery_training.py")
        with open(runner_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=str(runner_path))

        # Find run_recovery_training function definition
        func_def = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "run_recovery_training":
                func_def = node
                break

        assert func_def is not None, "run_recovery_training function not found"

        call_lines = {}
        for node in ast.walk(func_def):
            if isinstance(node, ast.Call):
                name = None
                if isinstance(node.func, ast.Name):
                    name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    name = node.func.attr
                if name in ("set_global_seed", "create_dataloaders", "build_resnet50"):
                    if name not in call_lines:
                        call_lines[name] = node.lineno

        assert "set_global_seed" in call_lines
        assert "create_dataloaders" in call_lines
        assert "build_resnet50" in call_lines
        assert call_lines["set_global_seed"] < call_lines["create_dataloaders"]
        assert call_lines["set_global_seed"] < call_lines["build_resnet50"]

