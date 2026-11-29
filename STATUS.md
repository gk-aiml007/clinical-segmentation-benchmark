# Clinical Segmentation Benchmark — Research State Ledger

- **Hardware & Environment:** **Verified** (2026-11-27, `.venv\Scripts\python.exe`)
  - **OS:** Windows 11 (`AMD64`)
  - **CPU:** `Intel(R) Core(TM) i3-1005G1 CPU @ 1.20GHz` (2 physical cores, 4 logical processors)
  - **System RAM:** 7.74 GB
  - **GPU / VRAM:** `Intel(R) UHD Graphics` (AdapterRAM: 1.00 GB / `1073741824` bytes); **no CUDA GPU** (`torch.cuda.is_available() == False`, CUDA VRAM: `0.0 GB`)
  - **Python:** `3.12.15`
  - **PyTorch:** `2.15.0+cpu` (CUDA version: `None`, CPU-only build)
  - **Verified Library Versions:**
    | Package | Version |
    | :--- | :--- |
    | `monai` | `1.6.2` |
    | `timm` | `1.0.31` |
    | `einops` | `0.8.2` |
    | `fvcore` | `0.1.5.post20221221` |
    | `scipy` | `1.18.1` |
    | `nibabel` | `5.5.0` |
    | `scikit-image` | `0.26.0` |
    | `pandas` | `3.1.1` |
    | `pytest` | `9.2.0` |
    | `matplotlib` | `3.11.2` |
    | `pyyaml` | `6.0.4` |
  - **Scaffold & Verification:**
    - Modular layout created: `configs/`, `data/`, `models/`, `metrics/`, `experiments/`, `tests/`, `utils/`, and `artifacts/{checkpoints,figures,logs,tables}`.
    - `utils/reproducibility.py` (`set_deterministic_seed`): Verified reproducible random draws across `random`, `numpy`, and `torch`, with `torch.backends.cudnn.deterministic == True` and `torch.backends.cudnn.benchmark == False`.
    - [`configs/experiment_config.yaml`](file:///c:/Users/vpnb7/Downloads/medical%20research/configs/experiment_config.yaml): Verified valid load (`dataset_name: Task04_Hippocampus`, `image_size: [256, 256]`, `in_channels: 1`, `num_classes: 3`, `target_param_budget: 2500000`, `batch_size: 8`, `epochs: 60`, `lr: 3e-4`, `weight_decay: 1e-4`, `rician_sigmas: [0.05, 0.15, 0.30]`, `kspace_downsample_factors: [2, 4, 8]`, `seeds: [42, 1024, 2026]`).
- **Dataset & Patient-Level Split Integrity:** **Verified** (MSD `Task04_Hippocampus`, 260 patients split strictly at patient ID level BEFORE 2D slice extraction; manifest at [`artifacts/logs/patient_splits.json`](file:///c:/Users/vpnb7/Downloads/medical%20research/artifacts/logs/patient_splits.json), loader in [`data/loaders.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/data/loaders.py)):
  - **Train:** `182` patients (`70.0%`), `4,405` axial slices (`256×256`)
  - **Validation:** `39` patients (`15.0%`), `947` axial slices (`256×256`)
  - **Test:** `39` patients (`15.0%`), `947` axial slices (`256×256`)
  - **Leakage Check (`tests/test_data_integrity.py::test_zero_patient_overlap`):** `0` patient overlap across all split pairs (`PASSED`).
- **Physics Degradation Engine:** **Verified** ([`data/degradations.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/data/degradations.py), audited via [`tests/test_data_integrity.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/tests/test_data_integrity.py) and [`artifacts/figures/physics_degradation_audit.png`](file:///c:/Users/vpnb7/Downloads/medical%20research/artifacts/figures/physics_degradation_audit.png)):
  - **Deterministic Seeding:** Bitwise-identical realizations (`torch.allclose(..., atol=1e-7)` and `torch.equal`) verified for `rician`, `kspace`, and `combined` modes using `torch.Generator(base_seed + sample_idx)`.
  - **Monotonic Quality Decay (10 test scans):**
    - Rician $\sigma = 0.05 \to 0.15 \to 0.30$: Mean PSNR `26.082 dB` $\to$ `16.949 dB` $\to$ `11.766 dB`; Mean SSIM `0.5277` $\to$ `0.1515` $\to$ `0.0521` (strictly decreasing per scan and on mean).
    - k-Space $2\times \to 4\times \to 8\times$: Mean PSNR `36.985 dB` $\to$ `32.897 dB` $\to$ `28.144 dB`; Mean SSIM `0.9902` $\to$ `0.9660` $\to$ `0.8728` (strictly decreasing per scan and on mean).
- **Architectures (Target Budget: 2.5M ± 0.25M Params):**
  - `BaselineUNet`: **Verified (Reference Anchor)** — **`2,624,421`** trainable parameters (`base_channels=18`, `layer_depth=28`, `norm_layers=27`, `InstanceNorm2d` + `GELU` + `1×1` residual skips + bilinear upsampling); forward/backward gradient flow verified on `(2, 1, 256, 256)` via [`tests/test_baseline_unet.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/tests/test_baseline_unet.py) ([`models/baseline_unet.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/models/baseline_unet.py)).
  - `FourierSegNet`: **Verified** — **`2,665,603`** trainable parameters (`+41,182` / `+1.57%` vs `BaselineUNet` anchor, within ±5% and `[2.25M, 2.75M]`; `base_channels=20`, `layer_depth=46`, `norm_layers=27`); AMP (`torch.amp.autocast('cuda')` + `cpu bfloat16`), `return_spectral_weights=True`, and odd/non-square `(2, 1, 129, 193)` forward/backward passes verified via [`tests/test_fourier_seg.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/tests/test_fourier_seg.py) ([`models/fourier_seg.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/models/fourier_seg.py)).
  - `HybridTransUNet`: **Verified** — **`2,676,947`** trainable parameters (`+52,526` / `+2.00%` vs `BaselineUNet` anchor, within ±5% and `[2.25M, 2.75M]`; `channels=(24, 48, 96, 144, 256)`, `window_size=8`, `layer_depth=77`, `norm_layers=42`); AMP (`torch.amp.autocast('cuda')` + `cpu bfloat16`) forward/backward passes verified with zero NaN gradients via [`tests/test_hybrid_trans.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/tests/test_hybrid_trans.py) ([`models/hybrid_trans.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/models/hybrid_trans.py)).
  - **Verified Iso-Parameter Comparison Table:**
    | Architecture | Trainable Params | Delta vs Anchor | Layer Depth | Norm Layers | Parity Status |
    | :--- | ---: | ---: | ---: | ---: | :--- |
    | `BaselineUNet` | `2,624,421` | `+0.00%` | `28` | `27` | Anchor (`PASS ±5%`) |
    | `FourierSegNet` | `2,665,603` | `+1.57%` | `46` | `27` | `PASS ±5%` |
    | `HybridTransUNet` | `2,676,947` | `+2.00%` | `77` | `42` | `PASS ±5%` |
- **Clinical & Hardware Metrics Harness:** **Verified** ([`metrics/segmentation.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/metrics/segmentation.py), [`metrics/efficiency.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/metrics/efficiency.py), [`tests/test_metrics.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/tests/test_metrics.py)):
  - **Clinical Metrics (`metrics/segmentation.py`):** Per-patient foreground-averaged DSC, IoU, HD95 (px), and NSD ($\tau = 2\text{ px}$) via `scipy.ndimage.distance_transform_edt`; deterministic empty-mask contracts verified (both empty $\rightarrow \text{DSC}=1.0, \text{HD95}=0.0$; one empty $\rightarrow \text{DSC}=0.0, \text{HD95}=\sqrt{H^2+W^2}$).
  - **Hardware Telemetry (`metrics/efficiency.py`):** `fvcore.nn.FlopCountAnalysis` with custom `aten::fft_rfft2` / `aten::fft_irfft2` ($5 H W C \log_2(H W)$) FLOP handlers, Batch=1 latency (median/mean/P95; CUDA `torch.cuda.Event` 50w/300i on GPU, CPU `perf_counter` 2w/5i on CPU-only host), Batch=16 throughput (`img/s`), and separate inference/training memory measurements (`0.00 MB` CUDA VRAM on CPU-only host; process RSS logged):
    | Architecture | Params | GFLOPs | FFT GFLOPs | Med ms | Mean ms | P95 ms | TP (b=16 img/s) | Inf/Trn VRAM (MB) | Inf/Trn RSS (MB) |
    | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    | `BaselineUNet` | `2,624,421` | `4.793` | `0.000` | `289.38` | `294.53` | `328.70` | `3.27` | `0.00 / 0.00` | `383.6 / 519.5` |
    | `FourierSegNet` | `2,665,603` | `5.379` | `0.721` | `446.81` | `448.99` | `470.52` | `2.07` | `0.00 / 0.00` | `470.0 / 306.7` |
    | `HybridTransUNet` | `2,676,947` | `4.061` | `0.000` | `722.58` | `724.04` | `899.48` | `1.84` | `0.00 / 0.00` | `324.8 / 526.2` |
- **Experimental Matrix (126 Conditioning Runs):** **0 / 126 completed (GPU-Ready Orchestrator Verified — Awaiting CUDA GPU Host)** ([`experiments/run_benchmark.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/experiments/run_benchmark.py), [`experiments/run_all.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/experiments/run_all.py), [`tests/test_run_all.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/tests/test_run_all.py)):
  - **Training & Evaluation Pipeline:** Verified end-to-end (CLI `--model [unet|fourier|hybrid] --train_mode [clean|augmented] --seed --epochs`, MONAI `DiceCELoss(include_background=False)`, `AdamW`, 5-epoch linear warmup + `CosineAnnealingLR`, AMP `GradScaler`, 7-condition evaluation). Prior 2-epoch verification logs/checkpoints cleared for a clean full-matrix start.
  - **Resumable 18-Run / 126-Evaluation Orchestrator (`experiments/run_all.py`):** Verified via `pytest tests/test_run_all.py -s` (`3 passed in 3.98s`):
    - `is_run_complete`: skips `(model, train_mode, seed)` only when all 7 valid non-NaN condition rows exist in `artifacts/logs/summary_results.csv`.
    - `verify_full_matrix`: asserts exact `126` summary rows and `126 × 39 = 4,914` patient rows with `0` NaNs and prints the grouped table.
    - `--dry_run`: confirmed all 18 scheduled runs (`3 models × 2 train_modes × 3 seeds [42, 1024, 2026]`, `epochs=60`).
  - **Run Command on GPU Host:** `.venv\Scripts\python.exe experiments/run_all.py` (or `python experiments/run_all.py --resume`).
  - **Cloud GPU Execution Bridge (Google Colab T4 Ready):** [`notebooks/run_on_colab.ipynb`](file:///c:/Users/vpnb7/Downloads/medical%20research/notebooks/run_on_colab.ipynb) + [`requirements.txt`](file:///c:/Users/vpnb7/Downloads/medical%20research/requirements.txt) (CUDA PyTorch preserved, T4 GPU check, `--resume` execution, 126-row verification, and automated GitHub pushback of `artifacts/logs/*.csv`, `artifacts/checkpoints/*_best.pt`, `artifacts/tables/`, `artifacts/figures/`, and `STATUS.md`).
- **Statistical & Pareto Synthesis:** **Scripts & Grounded Manuscript Scaffold Verified (Awaiting 126-Run GPU Results)** ([`experiments/statistical_analysis.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/experiments/statistical_analysis.py), [`experiments/generate_paper_figures.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/experiments/generate_paper_figures.py), [`tests/test_analysis_and_figures.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/tests/test_analysis_and_figures.py), [`artifacts/RESEARCH_MANUSCRIPT.md`](file:///c:/Users/vpnb7/Downloads/medical%20research/artifacts/RESEARCH_MANUSCRIPT.md)):
  - **Verification (`pytest tests/test_analysis_and_figures.py -s`):** `1 passed in 28.13s` (isolated `tmp_path` test verifying Mean ± Std, Median (IQR), 1,000-resample 95% Bootstrap CIs, Holm-Bonferroni corrected paired Wilcoxon tests, CSV/Markdown/LaTeX exports, and all 4 PNG figures).
  - **Manuscript Grounding:** [`artifacts/RESEARCH_MANUSCRIPT.md`](file:///c:/Users/vpnb7/Downloads/medical%20research/artifacts/RESEARCH_MANUSCRIPT.md) populated strictly with verified hardware, split, physics PSNR/SSIM, iso-parameter, and FLOP/telemetry data; Sections 4, 5, and 7 retain explicit `[PENDING GPU MATRIX]` placeholders until GPU execution finishes:
    1. `python experiments/run_all.py` (18 runs / 126 evaluations on CUDA GPU)
    2. `python experiments/statistical_analysis.py`
    3. `python experiments/generate_paper_figures.py`
- **End-to-End Codebase Integrity Audit:** **Verified (`2026-11-29`)**
  - **Full Test Suite (`pytest tests/ -v`):** **`21 passed, 0 failed`** in `182.24s (0:03:02)` across all 8 test files (`test_analysis_and_figures.py` [1], `test_baseline_unet.py` [1], `test_data_integrity.py` [3], `test_fourier_seg.py` [3], `test_hybrid_trans.py` [2], `test_integrity.py` [4], `test_metrics.py` [4], `test_run_all.py` [3]).
  - **Config, Signatures & Reproducibility:** Verified [`configs/experiment_config.yaml`](file:///c:/Users/vpnb7/Downloads/medical%20research/configs/experiment_config.yaml), [`utils/reproducibility.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/utils/reproducibility.py), and [`STATUS.md`](file:///c:/Users/vpnb7/Downloads/medical%20research/STATUS.md) match exact signatures across `data/`, `models/`, `metrics/`, and `experiments/`.
  - **Device Handling & CPU Fallback:** Verified `0` hardcoded `.cuda()` calls across all modules/tests; patched [`metrics/efficiency.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/metrics/efficiency.py) (`compute_model_flops`, `benchmark_hardware`) so passing `device="cuda"` without CUDA gracefully falls back to `cpu` and skips CUDA event timing (verified by `test_cpu_fallback_when_cuda_unavailable`), alongside [`experiments/run_benchmark.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/experiments/run_benchmark.py) (`device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`, `GradScaler("cuda", enabled=use_cuda_amp)`).
