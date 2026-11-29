"""Execute all 126 physics-conditioning evaluation runs (3 arches x 3 seeds x 14 conditions)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from src.dataset import load_cached_splits
from src.metrics import benchmark_hardware, compute_clinical_metrics
from src.models import MODEL_NAMES, build_model
from src.physics_degradation import CONDITIONS, degrade_dataset
from src.train import CHECKPOINT_DIR, SEEDS

MATRIX_PATH = Path("results/matrix_126.csv")
PATIENT_SCORES_PATH = Path("results/patient_scores_126.csv")


@torch.no_grad()
def predict_logits(model: torch.nn.Module, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
    model.eval()
    outputs: List[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(images[start : start + batch_size]).unsqueeze(1)
        logits = model(batch)
        outputs.append(logits.cpu().numpy())
    return np.concatenate(outputs, axis=0)


def main() -> None:
    torch.set_num_threads(4)
    splits = load_cached_splits()
    X_test, y_test, pid_test = splits["test"]
    unique_pids = sorted(set(pid_test.tolist()))
    print(f"Loaded test set: {len(X_test)} slices across {len(unique_pids)} unseen patients.")

    # Pre-generate all 14 deterministic degraded test sets
    degraded_sets: Dict[str, np.ndarray] = {}
    t_deg = time.perf_counter()
    for spec in CONDITIONS:
        degraded_sets[spec.name] = degrade_dataset(X_test, spec.name)
    print(f"Prepared 14 degraded test sets in {time.perf_counter() - t_deg:.2f}s.")

    # Benchmark hardware metrics once per architecture
    hw_metrics: Dict[str, dict] = {}
    for arch in MODEL_NAMES:
        m = build_model(arch)
        hw_metrics[arch] = benchmark_hardware(m)
        print(f"Hardware benchmark [{arch}]: {hw_metrics[arch]}")

    matrix_rows = []
    patient_rows = []
    run_id = 0

    for arch in MODEL_NAMES:
        hw = hw_metrics[arch]
        for seed in SEEDS:
            ckpt_path = CHECKPOINT_DIR / f"{arch}_seed{seed}.pt"
            assert ckpt_path.exists(), f"Missing checkpoint {ckpt_path}"
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = build_model(arch)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            for spec in CONDITIONS:
                run_id += 1
                X_deg = degraded_sets[spec.name]
                logits_np = predict_logits(model, X_deg, batch_size=32)
                clin = compute_clinical_metrics(logits_np, y_test)

                slice_dice = clin["per_slice_macro_dice"]
                slice_hd95 = clin["per_slice_hd95"]

                # Aggregate patient-level scores for paired statistical testing
                patient_dices = []
                for pid in unique_pids:
                    mask = pid_test == pid
                    p_dice = float(np.mean(slice_dice[mask]))
                    p_hd95 = float(np.mean(slice_hd95[mask]))
                    patient_dices.append(p_dice)
                    patient_rows.append(
                        {
                            "run_id": run_id,
                            "arch": arch,
                            "seed": seed,
                            "condition": spec.name,
                            "family": spec.family,
                            "severity": spec.severity,
                            "patient_id": pid,
                            "macro_dice": p_dice,
                            "hd95_px": p_hd95,
                        }
                    )

                matrix_rows.append(
                    {
                        "run_id": run_id,
                        "arch": arch,
                        "seed": seed,
                        "condition": spec.name,
                        "family": spec.family,
                        "severity": spec.severity,
                        "macro_dice": clin["macro_dice"],
                        "patient_macro_dice": float(np.mean(patient_dices)),
                        "dice_anterior": clin["dice_anterior"],
                        "dice_posterior": clin["dice_posterior"],
                        "macro_iou": clin["macro_iou"],
                        "hd95_px": clin["hd95_px"],
                        "assd_px": clin["assd_px"],
                        "ece": clin["ece"],
                        "empty_pred_rate": clin["empty_pred_rate"],
                        **hw,
                    }
                )

            print(f"Completed 14 conditions for {arch} seed={seed} ({run_id}/126)")

    df_matrix = pd.DataFrame(matrix_rows)
    df_patient = pd.DataFrame(patient_rows)

    assert len(df_matrix) == 126, f"Expected 126 rows, got {len(df_matrix)}"
    assert not df_matrix.isna().any().any(), "NaNs detected in matrix_126.csv"
    assert len(df_patient) == 126 * len(unique_pids)

    MATRIX_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_matrix.to_csv(MATRIX_PATH, index=False)
    df_patient.to_csv(PATIENT_SCORES_PATH, index=False)
    print(f"Saved {len(df_matrix)} runs to {MATRIX_PATH} and {len(df_patient)} patient rows to {PATIENT_SCORES_PATH}")


if __name__ == "__main__":
    main()
