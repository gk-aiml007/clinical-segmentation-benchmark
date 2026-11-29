"""Export 2x4 spatial and 2D log-magnitude Fourier diagnostic grid for physics degradations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from data.degradations import ClinicalSensorDegradation
from data.loaders import SLICE_INDEX_PATH, ClinicalMRIDataset


def _log_magnitude_spectrum(img_2d: np.ndarray) -> np.ndarray:
    kspace = np.fft.fftshift(np.fft.fft2(img_2d.astype(np.float64)))
    return np.log1p(np.abs(kspace))


def main() -> None:
    slice_index = json.loads(Path(SLICE_INDEX_PATH).read_text(encoding="utf-8"))
    ds = ClinicalMRIDataset(slice_index["test"], image_size=(256, 256), degradation=None)
    sample_idx = len(ds) // 2
    clean_t, _ = ds[sample_idx]
    clean_np = clean_t.squeeze(0).numpy()

    conditions = [
        ("Clean (Reference)", ClinicalSensorDegradation(mode="clean", base_seed=42)),
        ("Rician Noise ($\\sigma = 0.15$)", ClinicalSensorDegradation(mode="rician", sigma=0.15, base_seed=42)),
        ("k-Space Trunc. (4x)", ClinicalSensorDegradation(mode="kspace", downsample_factor=4, base_seed=42)),
        ("k-Space Trunc. (8x)", ClinicalSensorDegradation(mode="kspace", downsample_factor=8, base_seed=42)),
    ]

    spatial_imgs = []
    spectra = []
    metrics_labels = []
    for title, transform in conditions:
        deg_np = transform(clean_t, sample_idx=sample_idx).squeeze(0).numpy()
        spatial_imgs.append(deg_np)
        spectra.append(_log_magnitude_spectrum(deg_np))
        if transform.mode == "clean":
            metrics_labels.append("Reference\nPSNR: Inf | SSIM: 1.000")
        else:
            psnr = peak_signal_noise_ratio(clean_np, deg_np, data_range=1.0)
            ssim = structural_similarity(clean_np, deg_np, data_range=1.0)
            metrics_labels.append(f"PSNR: {psnr:.2f} dB | SSIM: {ssim:.3f}")

    vmax_spec = float(np.max(spectra[0]))

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6), dpi=200)
    for col, (title, _) in enumerate(conditions):
        ax_top = axes[0, col]
        ax_top.imshow(spatial_imgs[col], cmap="gray", vmin=0.0, vmax=1.0)
        ax_top.set_title(f"{title}\n{metrics_labels[col]}", fontsize=10, fontweight="bold", pad=6)
        ax_top.set_xticks([])
        ax_top.set_yticks([])

        ax_bot = axes[1, col]
        im_spec = ax_bot.imshow(spectra[col], cmap="inferno", vmin=0.0, vmax=vmax_spec)
        ax_bot.set_title("2D Log-Magnitude Spectrum", fontsize=9.5, pad=4)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])

    axes[0, 0].set_ylabel("Spatial Domain\n[0.0, 1.0]", fontsize=10.5, fontweight="bold")
    axes[1, 0].set_ylabel(r"Frequency Domain" + "\n" + r"$\log(1 + |\mathcal{F}(I)|)$", fontsize=10.5, fontweight="bold")

    cbar_ax = fig.add_axes([0.92, 0.11, 0.015, 0.34])
    cbar = fig.colorbar(im_spec, cax=cbar_ax)
    cbar.set_label(r"$\log(1 + |\mathcal{F}(I)|)$", fontsize=9.5)

    fig.suptitle(
        f"Physics Degradation Audit — MSD Task04_Hippocampus Test Scan (idx={sample_idx})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.06, right=0.90, top=0.86, bottom=0.05, hspace=0.22, wspace=0.10)

    out_path = Path("artifacts/figures/physics_degradation_audit.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved physics degradation audit grid to {out_path}")


if __name__ == "__main__":
    main()
