"""Mathematical and leakage integrity tests for splits and physics degradations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from data.degradations import ClinicalSensorDegradation
from data.loaders import SLICE_INDEX_PATH, SPLIT_MANIFEST_PATH, ClinicalMRIDataset

RICIAN_SIGMAS = (0.05, 0.15, 0.30)
KSPACE_FACTORS = (2, 4, 8)


def _load_evenly_spaced_test_scans(n_scans: int = 10) -> list[tuple[int, torch.Tensor]]:
    slice_index = json.loads(Path(SLICE_INDEX_PATH).read_text(encoding="utf-8"))
    ds = ClinicalMRIDataset(slice_index["test"], image_size=(256, 256), degradation=None)
    indices = np.linspace(0, len(ds) - 1, n_scans, dtype=int).tolist()
    scans = []
    for idx in indices:
        img, _ = ds[idx]
        scans.append((int(idx), img))
    return scans


def test_zero_patient_overlap() -> None:
    manifest = json.loads(Path(SPLIT_MANIFEST_PATH).read_text(encoding="utf-8"))
    patients = manifest["patients"]
    train_patients = patients["train"]
    val_patients = patients["val"]
    test_patients = patients["test"]

    assert set(train_patients).isdisjoint(val_patients), "Train/Val patient leakage!"
    assert set(train_patients).isdisjoint(test_patients), "Train/Test patient leakage!"
    assert set(val_patients).isdisjoint(test_patients), "Val/Test patient leakage!"
    assert manifest["patient_overlap"]["total_overlap"] == 0

    print(
        "\n[Patient & Slice Split Integrity] "
        f"Total patients={manifest['total_patients']} | "
        f"train={len(train_patients)} patients ({manifest['slice_counts']['train']} slices), "
        f"val={len(val_patients)} patients ({manifest['slice_counts']['val']} slices), "
        f"test={len(test_patients)} patients ({manifest['slice_counts']['test']} slices) | "
        f"overlap={manifest['patient_overlap']['total_overlap']}"
    )


def test_monotonic_quality_decay() -> None:
    scans = _load_evenly_spaced_test_scans(n_scans=10)

    rician_psnr = {s: [] for s in RICIAN_SIGMAS}
    rician_ssim = {s: [] for s in RICIAN_SIGMAS}
    kspace_psnr = {k: [] for k in KSPACE_FACTORS}
    kspace_ssim = {k: [] for k in KSPACE_FACTORS}

    for sample_idx, clean_t in scans:
        clean_np = clean_t.squeeze(0).numpy()

        # Rician monotonic decay per scan
        scan_r_psnr = []
        scan_r_ssim = []
        for sigma in RICIAN_SIGMAS:
            deg = ClinicalSensorDegradation(mode="rician", sigma=sigma, base_seed=42)
            deg_np = deg(clean_t, sample_idx=sample_idx).squeeze(0).numpy()
            p = float(peak_signal_noise_ratio(clean_np, deg_np, data_range=1.0))
            s = float(structural_similarity(clean_np, deg_np, data_range=1.0))
            rician_psnr[sigma].append(p)
            rician_ssim[sigma].append(s)
            scan_r_psnr.append(p)
            scan_r_ssim.append(s)
        assert scan_r_psnr[0] > scan_r_psnr[1] > scan_r_psnr[2], (
            f"Rician PSNR not strictly decreasing for scan {sample_idx}: {scan_r_psnr}"
        )
        assert scan_r_ssim[0] > scan_r_ssim[1] > scan_r_ssim[2], (
            f"Rician SSIM not strictly decreasing for scan {sample_idx}: {scan_r_ssim}"
        )

        # k-Space monotonic decay per scan
        scan_k_psnr = []
        scan_k_ssim = []
        for k in KSPACE_FACTORS:
            deg = ClinicalSensorDegradation(mode="kspace", downsample_factor=k, base_seed=42)
            deg_np = deg(clean_t, sample_idx=sample_idx).squeeze(0).numpy()
            p = float(peak_signal_noise_ratio(clean_np, deg_np, data_range=1.0))
            s = float(structural_similarity(clean_np, deg_np, data_range=1.0))
            kspace_psnr[k].append(p)
            kspace_ssim[k].append(s)
            scan_k_psnr.append(p)
            scan_k_ssim.append(s)
        assert scan_k_psnr[0] > scan_k_psnr[1] > scan_k_psnr[2], (
            f"k-space PSNR not strictly decreasing for scan {sample_idx}: {scan_k_psnr}"
        )
        assert scan_k_ssim[0] > scan_k_ssim[1] > scan_k_ssim[2], (
            f"k-space SSIM not strictly decreasing for scan {sample_idx}: {scan_k_ssim}"
        )

    mean_r_psnr = [float(np.mean(rician_psnr[s])) for s in RICIAN_SIGMAS]
    mean_r_ssim = [float(np.mean(rician_ssim[s])) for s in RICIAN_SIGMAS]
    mean_k_psnr = [float(np.mean(kspace_psnr[k])) for k in KSPACE_FACTORS]
    mean_k_ssim = [float(np.mean(kspace_ssim[k])) for k in KSPACE_FACTORS]

    assert mean_r_psnr[0] > mean_r_psnr[1] > mean_r_psnr[2]
    assert mean_r_ssim[0] > mean_r_ssim[1] > mean_r_ssim[2]
    assert mean_k_psnr[0] > mean_k_psnr[1] > mean_k_psnr[2]
    assert mean_k_ssim[0] > mean_k_ssim[1] > mean_k_ssim[2]

    print("\n[Monotonic Quality Decay across 10 Test Scans]")
    for sigma, mp, ms in zip(RICIAN_SIGMAS, mean_r_psnr, mean_r_ssim):
        print(f"  Rician sigma={sigma:.2f}: mean PSNR={mp:.3f} dB, mean SSIM={ms:.4f}")
    for k, mp, ms in zip(KSPACE_FACTORS, mean_k_psnr, mean_k_ssim):
        print(f"  k-Space {k}x:         mean PSNR={mp:.3f} dB, mean SSIM={ms:.4f}")


def test_deterministic_seeding() -> None:
    _, clean_t = _load_evenly_spaced_test_scans(n_scans=1)[0]

    for mode, kwargs in (
        ("rician", {"sigma": 0.15}),
        ("kspace", {"downsample_factor": 4}),
        ("combined", {"sigma": 0.15, "downsample_factor": 4}),
    ):
        t_a = ClinicalSensorDegradation(mode=mode, base_seed=42, **kwargs)
        t_b = ClinicalSensorDegradation(mode=mode, base_seed=42, **kwargs)

        out1 = t_a(clean_t, sample_idx=13)
        out2 = t_b(clean_t, sample_idx=13)
        assert torch.allclose(out1, out2, atol=1e-7), f"Not bitwise deterministic for {mode}"
        assert torch.equal(out1, out2), f"Exact equality failed for {mode}"

        if mode in ("rician", "combined"):
            out_diff = t_a(clean_t, sample_idx=14)
            assert not torch.allclose(out1, out_diff, atol=1e-5), (
                f"Expected distinct noise realization across sample_idx for {mode}"
            )
    print("\n[Deterministic Seeding] Bitwise identical realizations verified across rician/kspace/combined.")
