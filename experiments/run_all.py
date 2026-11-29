"""Resumable multi-seed orchestrator for the 18-run / 126-condition clinical benchmark matrix."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import yaml

MODELS = ("unet", "fourier", "hybrid")
TRAIN_MODES = ("clean", "augmented")
EXPECTED_CONDITIONS = (
    "clean",
    "rician_0.05",
    "rician_0.15",
    "rician_0.30",
    "kspace_2x",
    "kspace_4x",
    "kspace_8x",
)

DEFAULT_CONFIG = Path("configs/experiment_config.yaml")
DEFAULT_SUMMARY_CSV = Path("artifacts/logs/summary_results.csv")
DEFAULT_PATIENT_CSV = Path("artifacts/logs/patient_level_results.csv")
DEFAULT_SPLIT_MANIFEST = Path("artifacts/logs/patient_splits.json")


def is_run_complete(summary_csv: Path, model: str, train_mode: str, seed: int) -> bool:
    """Return True iff all 7 valid (non-NaN) condition rows exist for (model, train_mode, seed)."""
    if not summary_csv.exists():
        return False
    try:
        df = pd.read_csv(summary_csv)
    except Exception:
        return False
    required_cols = {"model", "train_mode", "seed", "test_condition"}
    if not required_cols.issubset(df.columns):
        return False

    sub = df[
        (df["model"] == model)
        & (df["train_mode"] == train_mode)
        & (df["seed"] == int(seed))
    ]
    if len(sub) != len(EXPECTED_CONDITIONS):
        return False
    if sub.isna().any().any():
        return False
    return set(sub["test_condition"].tolist()) == set(EXPECTED_CONDITIONS)


def verify_full_matrix(
    summary_csv: Path = DEFAULT_SUMMARY_CSV,
    patient_csv: Path = DEFAULT_PATIENT_CSV,
    split_manifest: Path = DEFAULT_SPLIT_MANIFEST,
    seeds: Sequence[int] | None = None,
) -> Dict[str, object]:
    """Verify exact 126 summary rows and 126 * N_test_patients patient rows with zero NaNs."""
    assert summary_csv.exists(), f"Missing summary CSV: {summary_csv}"
    assert patient_csv.exists(), f"Missing patient CSV: {patient_csv}"
    assert split_manifest.exists(), f"Missing patient split manifest: {split_manifest}"

    manifest = json.loads(split_manifest.read_text(encoding="utf-8"))
    n_test_patients = int(manifest["patient_counts"]["test"])

    if seeds is None:
        cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        seeds = [int(s) for s in cfg["experiment"]["seeds"]]

    summary_df = pd.read_csv(summary_csv)
    patient_df = pd.read_csv(patient_csv)

    assert not summary_df.isna().any().any(), "Missing/NaN values found in summary_results.csv!"
    assert not patient_df.isna().any().any(), "Missing/NaN values found in patient_level_results.csv!"

    expected_summary_rows = len(MODELS) * len(TRAIN_MODES) * len(seeds) * len(EXPECTED_CONDITIONS)
    expected_patient_rows = expected_summary_rows * n_test_patients

    assert len(summary_df) == expected_summary_rows, (
        f"Expected {expected_summary_rows} summary rows, found {len(summary_df)}"
    )
    assert len(patient_df) == expected_patient_rows, (
        f"Expected {expected_patient_rows} patient rows (126 * {n_test_patients}), found {len(patient_df)}"
    )
    assert patient_df["patient_id"].nunique() == n_test_patients, (
        f"Expected {n_test_patients} unique test patients, found {patient_df['patient_id'].nunique()}"
    )

    for m in MODELS:
        for mode in TRAIN_MODES:
            for seed in seeds:
                assert is_run_complete(summary_csv, m, mode, int(seed)), (
                    f"Incomplete condition rows for ({m}, {mode}, seed={seed})"
                )

    grouped = (
        summary_df.groupby(["model", "train_mode", "test_condition"], as_index=False)[
            ["dice_mean", "iou_mean", "hd95_mean", "nsd_mean"]
        ]
        .mean()
    )

    print(f"[Matrix Verification] summary_results.csv rows = {len(summary_df)} (0 NaNs)")
    print(
        f"[Matrix Verification] patient_level_results.csv rows = {len(patient_df)} "
        f"({expected_summary_rows} * {n_test_patients} patients, 0 NaNs)"
    )
    print("\n--- Grouped Summary Across Seeds (Model x Train Mode x Test Condition) ---")
    print(grouped.to_string(index=False))

    return {
        "summary_rows": int(len(summary_df)),
        "patient_rows": int(len(patient_df)),
        "n_test_patients": n_test_patients,
        "grouped_rows": int(len(grouped)),
    }


def build_schedule(seeds: Sequence[int]) -> List[dict]:
    schedule = []
    for m in MODELS:
        for mode in TRAIN_MODES:
            for seed in seeds:
                schedule.append({"model": m, "train_mode": mode, "seed": int(seed)})
    return schedule


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Orchestrate all 18 training runs (126 test evaluations) with automatic resume."
    )
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Skip (model, train_mode, seed) runs whose 7 condition rows already exist in summary_results.csv (enabled by default).",
    )
    parser.add_argument("--no_resume", action="store_false", dest="resume")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--verify_only", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seeds = [int(s) for s in cfg["experiment"]["seeds"]]
    epochs = int(args.epochs) if args.epochs is not None else int(cfg["training"]["epochs"])

    if args.verify_only:
        verify_full_matrix(
            summary_csv=DEFAULT_SUMMARY_CSV,
            patient_csv=DEFAULT_PATIENT_CSV,
            split_manifest=DEFAULT_SPLIT_MANIFEST,
            seeds=seeds,
        )
        return

    schedule = build_schedule(seeds)
    print(
        f"Benchmark Matrix: {len(schedule)} training runs "
        f"({len(MODELS)} models x {len(TRAIN_MODES)} modes x {len(seeds)} seeds) "
        f"x {len(EXPECTED_CONDITIONS)} conditions = {len(schedule) * len(EXPECTED_CONDITIONS)} evaluations "
        f"(epochs={epochs})"
    )

    for idx, job in enumerate(schedule, start=1):
        m, mode, seed = job["model"], job["train_mode"], job["seed"]
        done = args.resume and is_run_complete(DEFAULT_SUMMARY_CSV, m, mode, seed)
        status = "SKIP (complete)" if done else "RUN"
        print(f"[{idx:02d}/{len(schedule):02d}] {m:<7} | {mode:<9} | seed={seed:<4} -> {status}")

        if args.dry_run or done:
            continue

        cmd = [
            sys.executable,
            "experiments/run_benchmark.py",
            "--model",
            m,
            "--train_mode",
            mode,
            "--seed",
            str(seed),
            "--epochs",
            str(epochs),
            "--config",
            args.config,
        ]
        subprocess.run(cmd, check=True)

    if not args.dry_run:
        verify_full_matrix(
            summary_csv=DEFAULT_SUMMARY_CSV,
            patient_csv=DEFAULT_PATIENT_CSV,
            split_manifest=DEFAULT_SPLIT_MANIFEST,
            seeds=seeds,
        )


if __name__ == "__main__":
    main()
