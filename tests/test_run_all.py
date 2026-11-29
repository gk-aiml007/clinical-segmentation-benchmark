"""Tests for experiments/run_all.py resume logic, 126-row matrix verification, and dry-run schedule."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from experiments.run_all import (
    EXPECTED_CONDITIONS,
    MODELS,
    TRAIN_MODES,
    is_run_complete,
    verify_full_matrix,
)

SEEDS = (42, 1024, 2026)


def _build_synthetic_csvs(base_dir: Path, n_patients: int = 39) -> tuple[Path, Path]:
    summary_rows = []
    patient_rows = []
    pids = [f"hippocampus_{i:03d}" for i in range(n_patients)]

    for m in MODELS:
        for mode in TRAIN_MODES:
            for seed in SEEDS:
                for cond in EXPECTED_CONDITIONS:
                    summary_rows.append(
                        {
                            "model": m,
                            "train_mode": mode,
                            "seed": seed,
                            "test_condition": cond,
                            "n_patients": n_patients,
                            "n_slices": n_patients * 24,
                            "dice_mean": 0.80,
                            "dice_std": 0.05,
                            "iou_mean": 0.70,
                            "iou_std": 0.05,
                            "hd95_mean": 4.2,
                            "hd95_std": 1.1,
                            "nsd_mean": 0.85,
                            "nsd_std": 0.04,
                            "best_epoch": 50,
                            "best_val_dsc": 0.82,
                            "epochs": 60,
                            "train_time_sec": 120.0,
                        }
                    )
                    for pid in pids:
                        patient_rows.append(
                            {
                                "model": m,
                                "train_mode": mode,
                                "seed": seed,
                                "test_condition": cond,
                                "patient_id": pid,
                                "dice": 0.80,
                                "iou": 0.70,
                                "hd95": 4.2,
                                "nsd": 0.85,
                            }
                        )

    s_path = base_dir / "summary_results.csv"
    p_path = base_dir / "patient_level_results.csv"
    pd.DataFrame(summary_rows).to_csv(s_path, index=False)
    pd.DataFrame(patient_rows).to_csv(p_path, index=False)
    return s_path, p_path


def test_resume_logic(tmp_path: Path) -> None:
    s_path = tmp_path / "summary_results.csv"
    assert not is_run_complete(s_path, "unet", "clean", 42)

    s_full, _ = _build_synthetic_csvs(tmp_path)
    assert is_run_complete(s_full, "unet", "clean", 42)
    assert is_run_complete(s_full, "hybrid", "augmented", 2026)

    # Partial conditions (<7) should trigger re-run
    df = pd.read_csv(s_full)
    df_partial = df[~((df["model"] == "fourier") & (df["train_mode"] == "clean") & (df["seed"] == 1024) & (df["test_condition"] == "kspace_8x"))]
    p_partial = tmp_path / "summary_partial.csv"
    df_partial.to_csv(p_partial, index=False)
    assert not is_run_complete(p_partial, "fourier", "clean", 1024)
    assert is_run_complete(p_partial, "fourier", "clean", 42)

    # NaN value should trigger re-run
    df_nan = df.copy()
    mask = (df_nan["model"] == "unet") & (df_nan["train_mode"] == "augmented") & (df_nan["seed"] == 42) & (df_nan["test_condition"] == "rician_0.30")
    df_nan.loc[mask, "dice_mean"] = float("nan")
    p_nan = tmp_path / "summary_nan.csv"
    df_nan.to_csv(p_nan, index=False)
    assert not is_run_complete(p_nan, "unet", "augmented", 42)


def test_verify_full_matrix(tmp_path: Path) -> None:
    s_path, p_path = _build_synthetic_csvs(tmp_path, n_patients=39)
    res = verify_full_matrix(
        summary_csv=s_path,
        patient_csv=p_path,
        split_manifest=Path("artifacts/logs/patient_splits.json"),
        seeds=SEEDS,
    )
    assert res["summary_rows"] == 126
    assert res["patient_rows"] == 126 * 39
    assert res["grouped_rows"] == 3 * 2 * 7

    # Missing row must fail assertion
    df_bad = pd.read_csv(s_path).iloc[:-1]
    s_bad = tmp_path / "summary_bad.csv"
    df_bad.to_csv(s_bad, index=False)
    with pytest.raises(AssertionError):
        verify_full_matrix(summary_csv=s_bad, patient_csv=p_path, seeds=SEEDS)


def test_run_all_dry_run() -> None:
    proc = subprocess.run(
        [sys.executable, "experiments/run_all.py", "--dry_run"],
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    assert "18 training runs" in out
    assert "126 evaluations" in out
    assert "[18/18]" in out
    for m in MODELS:
        for mode in TRAIN_MODES:
            for seed in SEEDS:
                assert f"{m:<7} | {mode:<9} | seed={seed:<4}" in out
    print("\n" + out)
