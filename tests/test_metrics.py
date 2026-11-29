"""Verification tests for clinical segmentation metrics and hardware telemetry profiler."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import yaml

from metrics import (
    benchmark_hardware,
    compute_binary_metrics,
    compute_model_flops,
    compute_patient_metrics,
)
from models import BaselineUNet, FourierSegNet, HybridTransUNet


def test_segmentation_metrics_contracts() -> None:
    h, w = 256, 256
    diag = math.hypot(h, w)

    empty = np.zeros((h, w), dtype=bool)
    nonempty = np.zeros((h, w), dtype=bool)
    nonempty[64:128, 64:128] = True

    # Both empty -> DSC=1.0, HD95=0.0
    m_both_empty = compute_binary_metrics(empty, empty)
    assert m_both_empty["dsc"] == 1.0
    assert m_both_empty["iou"] == 1.0
    assert m_both_empty["hd95"] == 0.0
    assert m_both_empty["nsd"] == 1.0

    # Exactly one empty -> DSC=0.0, HD95=sqrt(H^2 + W^2)
    m_pred_empty = compute_binary_metrics(empty, nonempty)
    m_gt_empty = compute_binary_metrics(nonempty, empty)
    for m in (m_pred_empty, m_gt_empty):
        assert m["dsc"] == 0.0
        assert m["iou"] == 0.0
        assert math.isclose(m["hd95"], diag, rel_tol=1e-6)
        assert m["nsd"] == 0.0
        assert all(math.isfinite(v) for v in m.values())

    # Perfect overlap
    m_perf = compute_binary_metrics(nonempty, nonempty)
    assert m_perf["dsc"] == 1.0 and m_perf["hd95"] == 0.0 and m_perf["nsd"] == 1.0

    # 1-px shift -> HD95 = 1.0 px, NSD (tau=2 px) = 1.0
    shifted = np.zeros((h, w), dtype=bool)
    shifted[65:129, 64:128] = True
    m_shift = compute_binary_metrics(shifted, nonempty, nsd_tolerance=2.0)
    assert math.isclose(m_shift["hd95"], 1.0, abs_tol=1e-6)
    assert math.isclose(m_shift["nsd"], 1.0, abs_tol=1e-6)

    # Multi-class per-patient aggregation
    preds = np.zeros((3, h, w), dtype=np.int64)
    targets = np.zeros((3, h, w), dtype=np.int64)
    targets[:, 40:80, 40:80] = 1
    targets[:, 100:140, 100:140] = 2
    preds[:2] = targets[:2]  # Patient A: perfect
    # Patient B (slice 2): empty pred
    patient_res = compute_patient_metrics(
        preds, targets, patient_ids=["patA", "patA", "patB"], num_classes=3
    )
    assert patient_res["n_patients"] == 2
    assert math.isclose(patient_res["per_patient"]["patA"]["dsc"], 1.0, abs_tol=1e-6)
    assert math.isclose(patient_res["per_patient"]["patB"]["dsc"], 0.0, abs_tol=1e-6)
    assert math.isclose(patient_res["dsc_mean"], 0.5, abs_tol=1e-6)
    print("\n[Clinical Metrics Contracts] Empty-mask, 1px-shift, and patient aggregation PASSED.")


def test_custom_fft_flop_counting() -> None:
    cfg = yaml.safe_load(Path("configs/experiment_config.yaml").read_text(encoding="utf-8"))
    in_ch = int(cfg["data"]["in_channels"])
    num_classes = int(cfg["data"]["num_classes"])

    base = BaselineUNet(in_channels=in_ch, num_classes=num_classes)
    four = FourierSegNet(in_channels=in_ch, num_classes=num_classes)

    f_base = compute_model_flops(base, input_shape=(1, in_ch, 256, 256), device="cpu")
    f_four = compute_model_flops(four, input_shape=(1, in_ch, 256, 256), device="cpu")

    print(f"\n[FFT FLOP Counter] BaselineUNet={f_base['total_gflops']:.4f}G (FFT={f_base['fft_gflops']:.4f}G)")
    print(f"[FFT FLOP Counter] FourierSegNet={f_four['total_gflops']:.4f}G (FFT={f_four['fft_gflops']:.4f}G)")
    assert f_base["fft_gflops"] == 0.0
    assert f_four["fft_gflops"] > 0.0, "Custom FFT FLOP handler failed to count Fourier ops!"


def test_cpu_fallback_when_cuda_unavailable() -> None:
    base = BaselineUNet(in_channels=1, num_classes=3)
    res_flops = compute_model_flops(base, input_shape=(1, 1, 64, 64), device="cuda")
    res_hw = benchmark_hardware(
        base,
        device="cuda",
        input_shape=(1, 1, 64, 64),
        warmup=1,
        iters=1,
        throughput_batch_size=2,
        train_batch_size=2,
    )
    expected_dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert res_flops["total_gflops"] > 0.0
    assert res_hw["device"] == expected_dev
    assert res_hw["latency_mean_ms"] > 0.0


def test_hardware_telemetry_table() -> None:
    cfg = yaml.safe_load(Path("configs/experiment_config.yaml").read_text(encoding="utf-8"))
    in_ch = int(cfg["data"]["in_channels"])
    num_classes = int(cfg["data"]["num_classes"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models_list = [
        BaselineUNet(in_channels=in_ch, num_classes=num_classes),
        FourierSegNet(in_channels=in_ch, num_classes=num_classes),
        HybridTransUNet(in_channels=in_ch, num_classes=num_classes),
    ]

    rows = [benchmark_hardware(m, device=device) for m in models_list]

    print("\n" + "=" * 124)
    print(
        f"{'Architecture':<16} | {'Params':>9} | {'GFLOPs':>7} | {'FFT G':>6} | "
        f"{'Med ms':>8} | {'Mean ms':>8} | {'P95 ms':>8} | {'TP(b16)':>8} | "
        f"{'InfVRAM':>8} | {'TrnVRAM':>8} | {'InfRSS':>8} | {'TrnRSS':>8}"
    )
    print("-" * 124)
    for r in rows:
        print(
            f"{r['model_name']:<16} | {r['params']:>9,d} | {r['gflops']:>7.3f} | {r['fft_gflops']:>6.3f} | "
            f"{r['latency_median_ms']:>8.2f} | {r['latency_mean_ms']:>8.2f} | {r['latency_p95_ms']:>8.2f} | "
            f"{r['throughput_ips']:>8.2f} | {r['peak_infer_vram_mb']:>8.2f} | {r['peak_train_vram_mb']:>8.2f} | "
            f"{r['peak_infer_rss_mb']:>8.1f} | {r['peak_train_rss_mb']:>8.1f}"
        )
        assert r["gflops"] > 0.0
        assert r["latency_mean_ms"] > 0.0
        assert r["throughput_ips"] > 0.0
    print("=" * 124)
