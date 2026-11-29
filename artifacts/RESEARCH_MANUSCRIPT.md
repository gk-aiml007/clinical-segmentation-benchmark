# Iso-Parameter Evaluation of Frequency-Domain and Spatial Global-Context Architectures Under Physics-Accurate MRI Sensor Degradation

> **Status Note (Strict Scientific Grounding):** Sections 2, 3, and 6 report exact verified values from [`STATUS.md`](file:///c:/Users/vpnb7/Downloads/medical%20research/STATUS.md) on the local verification host (`Intel Core i3-1005G1`, CPU-only). Because the full 60-epoch, 18-run (`126`-evaluation) experimental matrix is queued for execution on a CUDA GPU host (`0 / 126` completed), Sections 4 and 5 retain explicit `[PENDING GPU MATRIX]` placeholders rather than fabricated numbers.

---

## Abstract
**Background & Objective:** Clinical MRI segmentation models trained on clean protocols frequently degrade under acquisition noise and accelerated k-space undersampling. We establish an iso-parameter (`2.5M ± 10%`), zero-leakage benchmark comparing convolutional (`BaselineUNet`), spectral-spatial (`FourierSegNet`), and hybrid shifted-window transformer (`HybridTransUNet`) architectures on Medical Segmentation Decathlon `Task04_Hippocampus` (`260` patients; `182` train / `39` val / `39` test).

**Methods:** We implement a deterministic MRI physics degradation engine simulating complex-quadrature Rician noise ($\sigma \in \{0.05, 0.15, 0.30\}$) and $1/k$ k-space truncation with Tukey roll-off and Gaussian PSF ($k \in \{2\times, 4\times, 8\times\}$) under strict `[0.0, 1.0]` normalization. All architectures are calibrated within `+2.00%` of the `BaselineUNet` anchor (`2,624,421`–`2,676,947` trainable parameters) and profiled with `fvcore.nn.FlopCountAnalysis` including custom `aten::fft_rfft2` / `aten::fft_irfft2` FLOP counters.

**Experimental Status:** `[PENDING GPU MATRIX]` — Cohort DSC, IoU, HD95, NSD, Holm-Bonferroni corrected Wilcoxon signed-rank tests, and spectral transfer analyses will be populated verbatim from `artifacts/tables/` upon completion of `python experiments/run_all.py` on a CUDA GPU host.

---

## 1. Introduction & Hypothesis
1. **Clinical Gap:** Small-footprint medical segmentation networks deployed on edge or scanner-side workstations face severe domain shifts from low-SNR Rician magnitude noise and accelerated k-space truncation, yet cross-architecture comparisons are frequently confounded by parameter-count disparities or slice-level patient leakage.
2. **Primary Hypothesis (Implicit Spectral Denoising):** We hypothesize that `FourierSegNet`—by mixing global frequency modes via 2D `rfft2`/`irfft2` alongside a local depthwise `3×3` branch—can learn an implicit low-pass spectral transfer function under physics-augmented training, preserving anatomical topology better under severe Rician corruption ($\sigma = 0.30$) than purely spatial CNNs (`BaselineUNet`) or local-window self-attention (`HybridTransUNet`), without exceeding a `2.5M ± 10%` parameter budget.
3. **Secondary Hypothesis (Zero-Shot vs. Physics-Augmented Training):** We evaluate whether training with online stochastic sensor perturbations ($\sigma \in [0, 0.20]$, $k \in \{1, 2, 4\}$, $p=0.5$) improves severe-corruption robustness without degrading clean-scan boundary precision (`HD95`, `NSD` at $\tau = 2\text{ px}$).

---

## 2. Dataset Integrity & Physics-Degradation Methodology

### 2.1 Patient-Level Zero-Leakage Cohort
- **Dataset:** MSD `Task04_Hippocampus` (`260` canonical 3D T1w MRI volumes; 3 classes: `Background`, `AnteriorHippocampus`, `PosteriorHippocampus`), resized per axial slice to `256×256` ([`data/loaders.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/data/loaders.py)).
- **Strict Split Before Slice Extraction (`split_seed=42`, [`artifacts/logs/patient_splits.json`](file:///c:/Users/vpnb7/Downloads/medical%20research/artifacts/logs/patient_splits.json)):**
  - **Train:** `182` patients (`70.0%`), `4,405` slices
  - **Validation:** `39` patients (`15.0%`), `947` slices
  - **Test:** `39` patients (`15.0%`), `947` slices
  - **Patient Overlap (`tests/test_data_integrity.py::test_zero_patient_overlap`):** `0` across all split pairs (`PASSED`).

### 2.2 Deterministic Sensor Degradation Contract ([`data/degradations.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/data/degradations.py))
- **Rician Noise:** $I_{\text{noisy}} = \text{clip}\!\left(\sqrt{(I + n_1)^2 + n_2^2},\, 0.0,\, 1.0\right)$ with $n_1, n_2 \sim \mathcal{N}(0, \sigma^2)$ generated via explicit `torch.Generator(base_seed + sample_idx)`.
- **k-Space Truncation + Gaussian PSF:** Centered 2D FFT (`torch.fft.fftshift(torch.fft.fft2(I))`) multiplied by a separable central $1/k$ Tukey window ($\alpha = 0.25$) and Gaussian optical transfer function ($\sigma_{\text{psf}} = 0.25 k$), reconstructed via `ifft2` magnitude and clamped to `[0.0, 1.0]`.
- **Verified Monotonic Decay Across 10 Unseen Test Scans (`tests/test_data_integrity.py`):**

| Degradation Tier | Mean PSNR (dB) | Mean SSIM |
| :--- | ---: | ---: |
| Rician $\sigma = 0.05$ | `26.082` | `0.5277` |
| Rician $\sigma = 0.15$ | `16.949` | `0.1515` |
| Rician $\sigma = 0.30$ | `11.766` | `0.0521` |
| k-Space $2\times$ | `36.985` | `0.9902` |
| k-Space $4\times$ | `32.897` | `0.9660` |
| k-Space $8\times$ | `28.144` | `0.8728` |

Diagnostic spatial and 2D log-magnitude Fourier spectra are verified in [`artifacts/figures/physics_degradation_audit.png`](file:///c:/Users/vpnb7/Downloads/medical%20research/artifacts/figures/physics_degradation_audit.png).

---

## 3. Architectural Formulations & Complexity Audit

### 3.1 Iso-Parameter Designs (`2.5M ± 10%` Budget)
1. **`BaselineUNet` ([`models/baseline_unet.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/models/baseline_unet.py)):** 4-stage residual encoder-decoder (`base_channels=18`; `Conv3×3 -> InstanceNorm2d -> GELU -> Conv3×3 -> InstanceNorm2d + Residual1×1`) with bilinear upsampling.
2. **`FourierSegNet` ([`models/fourier_seg.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/models/fourier_seg.py)):** 4-stage spectral-spatial U-Net (`base_channels=20`) using AMP-safe (`float32`, autocast-disabled) `rfft2`/`irfft2` factorized global spectral masks + depthwise `3×3` local branch, PreNorm (`InstanceNorm2d`), LayerScale, and Inverted Bottleneck MLP.
3. **`HybridTransUNet` ([`models/hybrid_trans.py`](file:///c:/Users/vpnb7/Downloads/medical%20research/models/hybrid_trans.py)):** Lightweight Depthwise Separable Residual blocks at Stages 1–2 (`24, 48` ch) paired with Windowed/Shifted-Window Multi-Head Self-Attention (`window_size=8`, 2D relative positional bias) + `ConvFFN` at Stages 3–4 and bottleneck (`96, 144, 256` ch).

### 3.2 Verified Parameter Parity & Hardware Telemetry (`(1, 1, 256, 256)`, CPU Verification Host)
FLOPs measured via `fvcore.nn.FlopCountAnalysis` with custom `aten::fft_rfft2` / `aten::fft_irfft2` handlers ($5 H W C \log_2(HW)$).

| Architecture | Params | Delta Anchor | Layer Depth | Norm Layers | Total GFLOPs | FFT GFLOPs | CPU Med / Mean / P95 (ms) | CPU TP (`b=16`, img/s) | Inf / Trn CUDA VRAM (MB) | Inf / Trn RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BaselineUNet` | `2,624,421` | `+0.00%` | `28` | `27` | `4.793` | `0.000` | `289.38 / 294.53 / 328.70` | `3.27` | `0.00 / 0.00` | `383.6 / 519.5` |
| `FourierSegNet` | `2,665,603` | `+1.57%` | `46` | `27` | `5.379` | `0.721` | `446.81 / 448.99 / 470.52` | `2.07` | `0.00 / 0.00` | `470.0 / 306.7` |
| `HybridTransUNet` | `2,676,947` | `+2.00%` | `77` | `42` | `4.061` | `0.000` | `722.58 / 724.04 / 899.48` | `1.84` | `0.00 / 0.00` | `324.8 / 526.2` |

*Note: On CUDA GPU hosts, `metrics/efficiency.py` automatically measures 50-warmup / 300-iteration `torch.cuda.Event` latency and `torch.cuda.max_memory_allocated()` inference/training VRAM.*

---

## 4. Quantitative & Statistical Results
`[PENDING GPU MATRIX EXECUTION — 0 / 126 evaluations completed]`

Once `python experiments/run_all.py` completes on a CUDA GPU (`3 models × 2 regimes × 3 seeds [42, 1024, 2026] × 60 epochs` $\rightarrow$ `126` condition evaluations across `39` test patients = `4,914` patient-level rows), run:
```bash
python experiments/statistical_analysis.py
python experiments/generate_paper_figures.py
```
and insert verbatim tables and figures from:
- Cohort Mean ± Std, Median (IQR), 95% Bootstrap CIs (`1,000` resamples): `artifacts/tables/statistical_summary.md` & `.tex`
- Paired Wilcoxon Signed-Rank Tests with Holm-Bonferroni correction: `artifacts/tables/wilcoxon_tests.md` & `.tex`
- Degradation trajectories (`fig1_degradation_curves.png`), Pareto frontier (`fig2_pareto_efficiency.png`), and qualitative boundary overlays (`fig4_qualitative_boundary_overlays.png`).

---

## 5. Spectral Filter Analysis
`[PENDING GPU MATRIX EXECUTION]`

Upon completion of `fourier_clean_seed*_best.pt` and `fourier_augmented_seed*_best.pt`, `experiments/generate_paper_figures.py` extracts `weight_real` and `weight_imag` across `enc1`, `enc3`, `bottleneck`, and `dec1` via `return_spectral_weights=True` to plot radially averaged power transfer profiles $|W(f)|^2$ in `artifacts/figures/fig3_spectral_forensics.png`, testing whether physics-augmented training induces high-frequency attenuation relative to clean training.

---

## 6. Limitations & Hardware Constraints
1. **CPU-Only Development Host:** Local verification ran on an `Intel(R) Core(TM) i3-1005G1 CPU @ 1.20GHz` (`2` cores / `4` threads, `7.74 GB` RAM, `0.0 GB` CUDA VRAM). Full 60-epoch training at `256×256` across `4,405` slices (`18` runs) requires CUDA GPU acceleration and cannot be completed within practical CPU wall-clock bounds.
2. **2D Slice Formulation & Native Resolution:** MSD `Task04_Hippocampus` volumes are cropped 3D hippocampal ROIs upsampled per axial slice to `256×256`; multi-slice 3D inter-plane context is not modeled.
3. **Simulated Sensor Physics:** Rician noise and centered Cartesian $1/k$ k-space truncation capture fundamental SNR and bandwidth limits, but omit multi-coil parallel imaging (`SENSE`/`GRAPPA`), non-Cartesian trajectories, and rigid patient motion ghosts.

---

## 7. Clinical Deployment Guidelines
`[PENDING GPU MATRIX EXECUTION — Final Pareto and clinical trade-off recommendations will be derived strictly from verified CUDA telemetry and Holm-Bonferroni significant outcomes in artifacts/tables/.]`
