"""Integrity and correctness tests for dataset splits, models, physics engine, and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.metrics import DIAGONAL_PENALTY_PX, compute_clinical_metrics
from src.models import MODEL_NAMES, TARGET_PARAMS_MAX, TARGET_PARAMS_MIN, build_model, count_parameters
from src.physics_degradation import CONDITIONS, apply_condition, degrade_dataset


def test_patient_split_zero_overlap() -> None:
    audit_path = Path("results/split_audit.json")
    cache_path = Path("data/processed/slices_cache.npz")
    assert audit_path.exists(), "Run `python -m src.dataset` before running integrity tests."
    assert cache_path.exists(), "Missing data/processed/slices_cache.npz."

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["total_patients"] == 260
    assert audit["patient_overlap"]["total_overlap"] == 0

    data = np.load(cache_path, allow_pickle=False)
    tr = set(data["pid_train"].tolist())
    va = set(data["pid_val"].tolist())
    te = set(data["pid_test"].tolist())
    assert tr.isdisjoint(va)
    assert tr.isdisjoint(te)
    assert va.isdisjoint(te)
    assert len(tr) == 170 and len(va) == 35 and len(te) == 55


def test_models_param_budget_and_shapes() -> None:
    x = torch.randn(2, 1, 64, 64)
    for name in MODEL_NAMES:
        model = build_model(name)
        n_params = count_parameters(model)
        assert TARGET_PARAMS_MIN <= n_params <= TARGET_PARAMS_MAX, (
            f"{name} has {n_params} params outside [{TARGET_PARAMS_MIN}, {TARGET_PARAMS_MAX}]"
        )
        out = model(x)
        assert out.shape == (2, 3, 64, 64)
        assert torch.isfinite(out).all()


def test_physics_conditions_deterministic_and_bounded() -> None:
    assert len(CONDITIONS) == 14
    rng = np.random.default_rng(99)
    img = np.clip(rng.uniform(0.1, 0.8, size=(64, 64)), 0.0, 1.0).astype(np.float32)

    for spec in CONDITIONS:
        d1 = apply_condition(img, spec.name, slice_idx=7)
        d2 = apply_condition(img, spec.name, slice_idx=7)
        assert d1.shape == (64, 64)
        assert d1.dtype == np.float32
        assert np.isfinite(d1).all()
        assert d1.min() >= 0.0 and d1.max() <= 1.0
        np.testing.assert_array_equal(d1, d2)

        if spec.name == "clean":
            np.testing.assert_array_equal(d1, img)
        else:
            diff = float(np.mean(np.abs(d1 - img)))
            assert diff > 1e-4, f"Condition {spec.name} produced trivial difference {diff}"

    stack = np.stack([img, img * 0.5], axis=0)
    deg_stack = degrade_dataset(stack, "rician_noise_mid")
    assert deg_stack.shape == (2, 64, 64)
    assert not np.allclose(deg_stack[0], deg_stack[1])


def test_clinical_metrics_perfect_and_empty_predictions() -> None:
    targets = np.zeros((2, 64, 64), dtype=np.int64)
    targets[:, 20:32, 20:32] = 1
    targets[:, 34:46, 20:32] = 2

    # Perfect prediction logits
    perfect_logits = np.full((2, 3, 64, 64), -10.0, dtype=np.float32)
    for cls_id in (0, 1, 2):
        perfect_logits[:, cls_id][targets == cls_id] = 10.0

    perf = compute_clinical_metrics(perfect_logits, targets)
    assert np.isclose(perf["macro_dice"], 1.0, atol=1e-6)
    assert np.isclose(perf["dice_anterior"], 1.0, atol=1e-6)
    assert np.isclose(perf["dice_posterior"], 1.0, atol=1e-6)
    assert np.isclose(perf["macro_iou"], 1.0, atol=1e-6)
    assert np.isclose(perf["hd95_px"], 0.0, atol=1e-6)
    assert np.isclose(perf["assd_px"], 0.0, atol=1e-6)
    assert perf["empty_pred_rate"] == 0.0

    # All-background (empty foreground) prediction logits
    empty_logits = np.full((2, 3, 64, 64), -10.0, dtype=np.float32)
    empty_logits[:, 0] = 10.0
    emp = compute_clinical_metrics(empty_logits, targets)
    assert emp["macro_dice"] == 0.0
    assert emp["macro_iou"] == 0.0
    assert np.isclose(emp["hd95_px"], DIAGONAL_PENALTY_PX, atol=1e-4)
    assert np.isclose(emp["assd_px"], DIAGONAL_PENALTY_PX, atol=1e-4)
    assert emp["empty_pred_rate"] == 1.0
    assert np.isfinite(emp["ece"])
