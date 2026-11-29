"""Isolated end-to-end verification tests for statistical_analysis.py and generate_paper_figures.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.generate_paper_figures import generate_all_figures
from experiments.run_all import EXPECTED_CONDITIONS, MODELS, TRAIN_MODES
from experiments.statistical_analysis import run_analysis
from models import BaselineUNet, FourierSegNet, HybridTransUNet


def _create_mock_benchmark_outputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    manifest = json.loads(Path("artifacts/logs/patient_splits.json").read_text(encoding="utf-8"))
    test_pids = manifest["patients"]["test"]
    rng = np.random.default_rng(77)

    summary_rows = []
    patient_rows = []
    for m in MODELS:
        base_bias = {"unet": 0.78, "fourier": 0.83, "hybrid": 0.81}[m]
        for mode in TRAIN_MODES:
            aug_bonus = 0.05 if mode == "augmented" else 0.0
            for seed in (42, 1024, 2026):
                for c_idx, cond in enumerate(EXPECTED_CONDITIONS):
                    decay = 0.03 * c_idx
                    dsc_m = max(0.2, base_bias + aug_bonus - decay)
                    hd_m = 4.0 + 2.5 * c_idx - (1.0 if mode == "augmented" else 0.0)
                    summary_rows.append(
                        {
                            "model": m,
                            "train_mode": mode,
                            "seed": seed,
                            "test_condition": cond,
                            "n_patients": len(test_pids),
                            "n_slices": len(test_pids) * 24,
                            "dice_mean": dsc_m,
                            "dice_std": 0.04,
                            "iou_mean": dsc_m * 0.85,
                            "iou_std": 0.04,
                            "hd95_mean": hd_m,
                            "hd95_std": 1.2,
                            "nsd_mean": min(0.99, dsc_m + 0.05),
                            "nsd_std": 0.04,
                            "best_epoch": 50,
                            "best_val_dsc": dsc_m + 0.02,
                            "epochs": 60,
                            "train_time_sec": 120.0,
                        }
                    )
                    for pid in test_pids:
                        d_p = float(np.clip(dsc_m + rng.normal(0.0, 0.03), 0.05, 0.99))
                        h_p = float(max(0.5, hd_m + rng.normal(0.0, 0.8)))
                        patient_rows.append(
                            {
                                "model": m,
                                "train_mode": mode,
                                "seed": seed,
                                "test_condition": cond,
                                "patient_id": pid,
                                "dice": d_p,
                                "iou": d_p * 0.85,
                                "hd95": h_p,
                                "nsd": min(0.99, d_p + 0.04),
                            }
                        )

    s_csv = tmp_path / "summary_results.csv"
    p_csv = tmp_path / "patient_level_results.csv"
    pd.DataFrame(summary_rows).to_csv(s_csv, index=False)
    pd.DataFrame(patient_rows).to_csv(p_csv, index=False)

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for m_key, cls in (("unet", BaselineUNet), ("fourier", FourierSegNet), ("hybrid", HybridTransUNet)):
        mod = cls(in_channels=1, num_classes=3)
        torch.save({"model_state_dict": mod.state_dict()}, ckpt_dir / f"{m_key}_clean_seed42_best.pt")
    mod_aug = FourierSegNet(in_channels=1, num_classes=3)
    torch.save({"model_state_dict": mod_aug.state_dict()}, ckpt_dir / "fourier_augmented_seed42_best.pt")

    tel_json = tmp_path / "telemetry.json"
    tel_json.write_text(
        json.dumps(
            [
                {"model": "unet", "gflops": 4.793, "latency_mean_ms": 294.53, "peak_infer_vram_mb": 0.0, "peak_infer_rss_mb": 383.6},
                {"model": "fourier", "gflops": 5.379, "latency_mean_ms": 448.99, "peak_infer_vram_mb": 0.0, "peak_infer_rss_mb": 470.0},
                {"model": "hybrid", "gflops": 4.061, "latency_mean_ms": 724.04, "peak_infer_vram_mb": 0.0, "peak_infer_rss_mb": 324.8},
            ]
        ),
        encoding="utf-8",
    )
    return s_csv, p_csv, ckpt_dir, tel_json


def test_statistical_analysis_and_paper_figures_isolated(tmp_path: Path) -> None:
    s_csv, p_csv, ckpt_dir, tel_json = _create_mock_benchmark_outputs(tmp_path)
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"

    df_stats, df_wilcoxon = run_analysis(
        patient_csv=p_csv,
        summary_csv=s_csv,
        out_dir=tables_dir,
        n_boot=200,
        seed=42,
    )
    assert len(df_stats) == 42
    assert len(df_wilcoxon) == 56
    for fname in (
        "statistical_summary.csv",
        "statistical_summary.md",
        "statistical_summary.tex",
        "wilcoxon_tests.csv",
        "wilcoxon_tests.md",
        "wilcoxon_tests.tex",
    ):
        fpath = tables_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing table {fname}"

    fig_paths = generate_all_figures(
        patient_csv=p_csv,
        summary_csv=s_csv,
        checkpoints_dir=ckpt_dir,
        out_dir=figures_dir,
        telemetry_json=tel_json,
    )
    assert len(fig_paths) == 4
    for fp in fig_paths:
        assert fp.exists() and fp.stat().st_size > 10_000, f"Missing or empty figure {fp}"
