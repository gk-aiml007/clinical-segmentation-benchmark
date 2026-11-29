"""Clinical segmentation metrics and CPU hardware benchmarking harness."""

from __future__ import annotations

import math
import os
import time
import tracemalloc
from typing import Dict, Tuple

import numpy as np
import psutil
import torch
import torch.nn as nn
from scipy.ndimage import binary_erosion, distance_transform_edt

from src.models import SpectralConv2d, count_parameters

DIAGONAL_PENALTY_PX = float(math.hypot(64.0, 64.0))  # 90.5097 px


def _surface_pixels(mask: np.ndarray) -> np.ndarray:
    eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return mask ^ eroded


def _slice_surface_distances(
    pred_fg: np.ndarray, gt_fg: np.ndarray
) -> Tuple[float, float, bool]:
    """Return (hd95_px, assd_px, is_empty_pred_for_nonempty_gt) for a 2D foreground mask."""
    gt_any = bool(gt_fg.any())
    pred_any = bool(pred_fg.any())

    if not gt_any and not pred_any:
        return 0.0, 0.0, False
    if gt_any and not pred_any:
        return DIAGONAL_PENALTY_PX, DIAGONAL_PENALTY_PX, True
    if not gt_any and pred_any:
        return DIAGONAL_PENALTY_PX, DIAGONAL_PENALTY_PX, False

    pred_surf = _surface_pixels(pred_fg)
    gt_surf = _surface_pixels(gt_fg)

    dt_gt = distance_transform_edt(~gt_surf)
    dt_pred = distance_transform_edt(~pred_surf)

    d_p2g = dt_gt[pred_surf]
    d_g2p = dt_pred[gt_surf]
    all_d = np.concatenate([d_p2g, d_g2p])

    hd95 = float(np.percentile(all_d, 95))
    assd = float(0.5 * (d_p2g.mean() + d_g2p.mean()))
    return hd95, assd, False


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error over all pixels."""
    confidences = np.max(probs, axis=1).ravel()
    preds = np.argmax(probs, axis=1).ravel()
    accuracies = (preds == targets.ravel()).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return float(ece)


def compute_clinical_metrics(logits_np: np.ndarray, targets_np: np.ndarray) -> dict:
    """Compute clinical segmentation metrics and per-slice arrays from (N, 3, H, W) logits."""
    probs = _softmax_np(logits_np.astype(np.float64))
    preds = np.argmax(logits_np, axis=1)
    n_slices = len(targets_np)

    dice_c1_list = []
    dice_c2_list = []
    iou_c1_list = []
    iou_c2_list = []
    per_slice_macro_dice = np.zeros(n_slices, dtype=np.float64)
    per_slice_hd95 = np.zeros(n_slices, dtype=np.float64)
    per_slice_assd = np.zeros(n_slices, dtype=np.float64)
    empty_pred_count = 0
    nonempty_gt_count = 0

    for i in range(n_slices):
        p_i = preds[i]
        t_i = targets_np[i]

        slice_dices = []
        for cls_id, d_list, iou_list in (
            (1, dice_c1_list, iou_c1_list),
            (2, dice_c2_list, iou_c2_list),
        ):
            p_c = p_i == cls_id
            t_c = t_i == cls_id
            inter = int(np.logical_and(p_c, t_c).sum())
            p_sum = int(p_c.sum())
            t_sum = int(t_c.sum())
            denom = p_sum + t_sum
            if denom > 0:
                d_val = (2.0 * inter) / denom
                union = denom - inter
                iou_val = inter / union if union > 0 else 1.0
                d_list.append(d_val)
                iou_list.append(iou_val)
                slice_dices.append(d_val)

        per_slice_macro_dice[i] = float(np.mean(slice_dices)) if slice_dices else 1.0

        t_fg = t_i > 0
        p_fg = p_i > 0
        if t_fg.any():
            nonempty_gt_count += 1
        hd95, assd, is_empty = _slice_surface_distances(p_fg, t_fg)
        per_slice_hd95[i] = hd95
        per_slice_assd[i] = assd
        if is_empty:
            empty_pred_count += 1

    dice_ant = float(np.mean(dice_c1_list)) if dice_c1_list else 1.0
    dice_post = float(np.mean(dice_c2_list)) if dice_c2_list else 1.0
    iou_ant = float(np.mean(iou_c1_list)) if iou_c1_list else 1.0
    iou_post = float(np.mean(iou_c2_list)) if iou_c2_list else 1.0

    macro_dice = 0.5 * (dice_ant + dice_post)
    macro_iou = 0.5 * (iou_ant + iou_post)
    empty_pred_rate = (
        float(empty_pred_count / nonempty_gt_count) if nonempty_gt_count > 0 else 0.0
    )

    return {
        "macro_dice": float(macro_dice),
        "dice_anterior": dice_ant,
        "dice_posterior": dice_post,
        "macro_iou": float(macro_iou),
        "hd95_px": float(np.mean(per_slice_hd95)),
        "assd_px": float(np.mean(per_slice_assd)),
        "ece": compute_ece(probs, targets_np, n_bins=10),
        "empty_pred_rate": empty_pred_rate,
        "per_slice_macro_dice": per_slice_macro_dice,
        "per_slice_hd95": per_slice_hd95,
    }


def estimate_macs(model: nn.Module, input_shape: Tuple[int, int, int, int] = (1, 1, 64, 64)) -> int:
    """Estimate forward MACs via module hooks for Conv, Linear, Attention, and SpectralConv2d."""
    macs_total = 0
    handles = []

    def conv_hook(mod: nn.Conv2d, inp: tuple, out: torch.Tensor) -> None:
        nonlocal macs_total
        _, _, out_h, out_w = out.shape
        k_h, k_w = mod.kernel_size
        macs_per_out = (mod.in_channels // mod.groups) * k_h * k_w
        macs_total += out.shape[0] * mod.out_channels * out_h * out_w * macs_per_out

    def conv_t_hook(mod: nn.ConvTranspose2d, inp: tuple, out: torch.Tensor) -> None:
        nonlocal macs_total
        x = inp[0]
        _, _, in_h, in_w = x.shape
        k_h, k_w = mod.kernel_size
        macs_total += x.shape[0] * mod.in_channels * (mod.out_channels // mod.groups) * k_h * k_w * in_h * in_w

    def linear_hook(mod: nn.Linear, inp: tuple, out: torch.Tensor) -> None:
        nonlocal macs_total
        elems = out.numel() // mod.out_features
        macs_total += elems * mod.in_features * mod.out_features

    def mha_hook(mod: nn.MultiheadAttention, inp: tuple, out: tuple) -> None:
        nonlocal macs_total
        q = inp[0]
        if mod.batch_first:
            b, seq_len, embed_dim = q.shape
        else:
            seq_len, b, embed_dim = q.shape
        # QKV projections + attention score/context + output projection
        macs_total += b * (4 * seq_len * embed_dim * embed_dim + 2 * seq_len * seq_len * embed_dim)

    def spectral_hook(mod: SpectralConv2d, inp: tuple, out: torch.Tensor) -> None:
        nonlocal macs_total
        x = inp[0]
        b, _, h, w = x.shape
        m1 = min(mod.modes1, h // 2)
        m2 = min(mod.modes2, w // 2 + 1)
        # 2 bands (top + bottom), 4 real mults per complex mult
        macs_total += b * 2 * m1 * m2 * mod.in_ch * mod.out_ch * 4
        # Approximate 2D rfft2 + irfft2 butterfly cost: C * H * W * log2(H * W)
        fft_ops = int((mod.in_ch + mod.out_ch) * h * w * math.log2(max(2, h * w)))
        macs_total += b * fft_ops

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.ConvTranspose2d):
            handles.append(m.register_forward_hook(conv_t_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.MultiheadAttention):
            handles.append(m.register_forward_hook(mha_hook))
        elif isinstance(m, SpectralConv2d):
            handles.append(m.register_forward_hook(spectral_hook))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        dummy = torch.zeros(input_shape, dtype=torch.float32)
        model(dummy)
    for h in handles:
        h.remove()
    if was_training:
        model.train()
    return int(macs_total)


def benchmark_hardware(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 1, 64, 64),
    warmup: int = 10,
    iters: int = 40,
    batch_throughput: int = 16,
) -> Dict[str, float]:
    """Measure parameters, model size, MACs, single-slice latency, throughput, and peak RAM."""
    model.eval()
    params = count_parameters(model)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buf_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    model_size_mb = (param_bytes + buf_bytes) / (1024**2)
    macs_m = estimate_macs(model, input_shape) / 1e6

    x_single = torch.randn(input_shape, dtype=torch.float32)
    x_batch = torch.randn((batch_throughput, *input_shape[1:]), dtype=torch.float32)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x_single)

        latencies_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(x_single)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Measure throughput at batch_size=16
        for _ in range(3):
            _ = model(x_batch)
        t_start = time.perf_counter()
        n_batches = 10
        for _ in range(n_batches):
            _ = model(x_batch)
        elapsed_batch = time.perf_counter() - t_start
        throughput_sps = (n_batches * batch_throughput) / max(elapsed_batch, 1e-9)

    tracemalloc.start()
    with torch.no_grad():
        _ = model(x_batch)
    _, py_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024**2)

    return {
        "params": int(params),
        "model_size_mb": round(float(model_size_mb), 3),
        "macs_m": round(float(macs_m), 2),
        "latency_ms_mean": round(float(np.mean(latencies_ms)), 3),
        "latency_ms_p95": round(float(np.percentile(latencies_ms, 95)), 3),
        "throughput_sps": round(float(throughput_sps), 2),
        "peak_alloc_mb": round(float(py_peak_bytes / (1024**2)), 3),
        "process_rss_mb": round(float(rss_mb), 2),
    }
