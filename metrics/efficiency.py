"""Hardware telemetry profiler (fvcore FLOPs + custom FFT handlers, latency, throughput, memory)."""

from __future__ import annotations

import gc
import math
import os
import time
import tracemalloc
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil
import torch
import torch.nn as nn
from fvcore.nn import FlopCountAnalysis
from fvcore.nn.jit_handles import get_shape


def fft2d_flop_jit(inputs: List[Any], outputs: List[Any]) -> float:
    """Count 2D FFT/IFFT FLOPs as 5 * H * W * C * log2(H * W) per batch item."""
    in_shape = get_shape(inputs[0])
    out_shape = get_shape(outputs[0])
    # Real tensor holds full spatial (H, W) whereas half-plane rfft2 tensor holds (H, W//2 + 1)
    b = in_shape[0]
    c = in_shape[1] if len(in_shape) >= 4 else 1
    h = max(in_shape[-2], out_shape[-2])
    w = max(in_shape[-1], out_shape[-1])
    return float(b) * 5.0 * float(h) * float(w) * float(c) * math.log2(max(2, h * w))


def _zero_flop_jit(inputs: List[Any], outputs: List[Any]) -> float:
    return 0.0


FFT_OP_NAMES = (
    "aten::fft_rfft2",
    "aten::fft_irfft2",
    "aten::_fft_r2c",
    "aten::_fft_c2r",
)


def compute_model_flops(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 1, 256, 256),
    device: torch.device | str = "cpu",
) -> Dict[str, object]:
    """Compute total GFLOPs and FFT-specific GFLOPs using fvcore.nn.FlopCountAnalysis."""
    requested = torch.device(device)
    is_cuda = requested.type == "cuda" and torch.cuda.is_available()
    dev = requested if is_cuda else torch.device("cpu")
    model_eval = model.to(dev)
    model_eval.eval()
    dummy = torch.randn(input_shape, device=dev, dtype=torch.float32)

    fca_with_fft = FlopCountAnalysis(model_eval, dummy)
    fca_with_fft.unsupported_ops_warnings(False)
    fca_with_fft.uncalled_modules_warnings(False)
    for op_name in FFT_OP_NAMES:
        fca_with_fft.set_op_handle(op_name, fft2d_flop_jit)
    total_flops = float(fca_with_fft.total())
    by_op = {k: float(v) for k, v in fca_with_fft.by_operator().items()}

    fca_no_fft = FlopCountAnalysis(model_eval, dummy)
    fca_no_fft.unsupported_ops_warnings(False)
    fca_no_fft.uncalled_modules_warnings(False)
    for op_name in FFT_OP_NAMES:
        fca_no_fft.set_op_handle(op_name, _zero_flop_jit)
    non_fft_flops = float(fca_no_fft.total())

    fft_flops = max(0.0, total_flops - non_fft_flops)
    return {
        "total_flops": total_flops,
        "total_gflops": round(total_flops / 1e9, 4),
        "fft_flops": fft_flops,
        "fft_gflops": round(fft_flops / 1e9, 4),
        "by_operator": by_op,
    }


def benchmark_hardware(
    model: nn.Module,
    device: torch.device | str = "cpu",
    input_shape: Tuple[int, int, int, int] = (1, 1, 256, 256),
    warmup: int | None = None,
    iters: int | None = None,
    throughput_batch_size: int = 16,
    train_batch_size: int = 4,
) -> Dict[str, object]:
    """Profile FLOPs (incl. FFT), latency (batch=1), throughput (batch=16), and peak memory."""
    requested = torch.device(device)
    is_cuda = requested.type == "cuda" and torch.cuda.is_available()
    dev = requested if is_cuda else torch.device("cpu")
    model = model.to(dev)

    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    flops_info = compute_model_flops(model, input_shape=input_shape, device=dev)

    n_warmup = warmup if warmup is not None else (50 if is_cuda else 2)
    n_iters = iters if iters is not None else (300 if is_cuda else 5)

    # 1. Peak Inference Memory + Batch=1 Latency
    model.eval()
    x_single = torch.randn(input_shape, device=dev, dtype=torch.float32)

    proc = psutil.Process(os.getpid())
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    else:
        tracemalloc.start()

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x_single)

        latencies_ms: List[float] = []
        if is_cuda:
            torch.cuda.synchronize(dev)
            for _ in range(n_iters):
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                start_ev.record()
                _ = model(x_single)
                end_ev.record()
                torch.cuda.synchronize(dev)
                latencies_ms.append(float(start_ev.elapsed_time(end_ev)))
        else:
            for _ in range(n_iters):
                t0 = time.perf_counter()
                _ = model(x_single)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    if is_cuda:
        peak_infer_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024**2))
        peak_infer_rss_mb = float(proc.memory_info().rss / (1024**2))
    else:
        _, py_peak_infer = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_infer_vram_mb = 0.0
        peak_infer_rss_mb = float(proc.memory_info().rss / (1024**2))

    # 2. Throughput (Batch=16)
    x_batch = torch.randn(
        (throughput_batch_size, *input_shape[1:]), device=dev, dtype=torch.float32
    )
    n_tp_warmup = 10 if is_cuda else 1
    n_tp_iters = 20 if is_cuda else 1
    with torch.no_grad():
        for _ in range(n_tp_warmup):
            _ = model(x_batch)
        if is_cuda:
            torch.cuda.synchronize(dev)
        t_start = time.perf_counter()
        for _ in range(n_tp_iters):
            _ = model(x_batch)
        if is_cuda:
            torch.cuda.synchronize(dev)
        elapsed_tp = time.perf_counter() - t_start
    throughput_ips = (n_tp_iters * throughput_batch_size) / max(elapsed_tp, 1e-9)
    del x_batch
    gc.collect()

    # 3. Peak Training Step Memory (Forward + Loss + Backward)
    model.train()
    model.zero_grad(set_to_none=True)
    x_train = torch.randn(
        (train_batch_size, *input_shape[1:]), device=dev, dtype=torch.float32
    )
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    else:
        tracemalloc.start()

    out = model(x_train)
    loss = out.square().mean()
    loss.backward()
    model.zero_grad(set_to_none=True)

    if is_cuda:
        torch.cuda.synchronize(dev)
        peak_train_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024**2))
        peak_train_rss_mb = float(proc.memory_info().rss / (1024**2))
    else:
        _, py_peak_train = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_train_vram_mb = 0.0
        peak_train_rss_mb = float(proc.memory_info().rss / (1024**2))

    del x_train, out, loss
    gc.collect()

    return {
        "model_name": model.__class__.__name__,
        "device": str(dev),
        "params": int(params),
        "gflops": flops_info["total_gflops"],
        "fft_gflops": flops_info["fft_gflops"],
        "latency_median_ms": round(float(np.median(latencies_ms)), 3),
        "latency_mean_ms": round(float(np.mean(latencies_ms)), 3),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "throughput_ips": round(float(throughput_ips), 2),
        "peak_infer_vram_mb": round(peak_infer_vram_mb, 2),
        "peak_train_vram_mb": round(peak_train_vram_mb, 2),
        "peak_infer_rss_mb": round(peak_infer_rss_mb, 2),
        "peak_train_rss_mb": round(peak_train_rss_mb, 2),
        "warmup_iters": n_warmup,
        "timed_iters": n_iters,
    }
