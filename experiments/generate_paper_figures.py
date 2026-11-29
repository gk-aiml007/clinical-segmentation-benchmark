"""Publication-quality figure suite (4 figures) for MICCAI / IEEE TMI manuscript."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data.degradations import ClinicalSensorDegradation
from data.loaders import ClinicalMRIDataset, prepare_patient_splits_and_index
from experiments.statistical_analysis import bootstrap_ci_mean
from metrics.efficiency import benchmark_hardware
from models import BaselineUNet, FourierSegNet, HybridTransUNet

MODELS = ("unet", "fourier", "hybrid")
MODEL_DISPLAY = {
    "unet": "BaselineUNet",
    "fourier": "FourierSegNet",
    "hybrid": "HybridTransUNet",
}
COLORS = {
    "unet": "#1f77b4",
    "fourier": "#d95f02",
    "hybrid": "#1b9e77",
}
MARKERS = {
    "unet": "o",
    "fourier": "s",
    "hybrid": "^",
}


def plot_fig1_degradation_curves(df_pat: pd.DataFrame, out_path: Path) -> None:
    """2x2 grid: DSC and HD95 across Rician noise and k-Space truncation with 95% CIs."""
    pat_agg = (
        df_pat.groupby(["model", "train_mode", "test_condition", "patient_id"], as_index=False)[
            ["dice", "hd95"]
        ]
        .mean()
    )

    rician_conds = ["clean", "rician_0.05", "rician_0.15", "rician_0.30"]
    rician_labels = ["0.00\n(Clean)", "0.05", "0.15", "0.30"]
    kspace_conds = ["clean", "kspace_2x", "kspace_4x", "kspace_8x"]
    kspace_labels = ["1x\n(Clean)", "2x", "4x", "8x"]

    panels = [
        ("dice", rician_conds, rician_labels, r"Rician Noise $\sigma$", "Dice Similarity Coefficient (DSC)"),
        ("dice", kspace_conds, kspace_labels, "k-Space Truncation Factor", "Dice Similarity Coefficient (DSC)"),
        ("hd95", rician_conds, rician_labels, r"Rician Noise $\sigma$", "HD95 (px)"),
        ("hd95", kspace_conds, kspace_labels, "k-Space Truncation Factor", "HD95 (px)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), dpi=220)
    x_pos = np.arange(4)

    for ax, (metric, conds, xlabels, xlabel, ylabel) in zip(axes.ravel(), panels):
        for model in MODELS:
            for train_mode, ls in (("clean", "--"), ("augmented", "-")):
                means, lo_ci, hi_ci = [], [], []
                for c in conds:
                    vals = pat_agg[
                        (pat_agg["model"] == model)
                        & (pat_agg["train_mode"] == train_mode)
                        & (pat_agg["test_condition"] == c)
                    ][metric].to_numpy(dtype=np.float64)
                    m_val = float(np.mean(vals))
                    lo, hi = bootstrap_ci_mean(vals, n_boot=1000, seed=42)
                    means.append(m_val)
                    lo_ci.append(lo)
                    hi_ci.append(hi)

                label = f"{MODEL_DISPLAY[model]} ({'Zero-Shot Clean' if train_mode == 'clean' else 'Augmented'})"
                alpha_fill = 0.14 if train_mode == "augmented" else 0.08
                ax.plot(
                    x_pos,
                    means,
                    color=COLORS[model],
                    linestyle=ls,
                    marker=MARKERS[model],
                    linewidth=2.0,
                    label=label,
                )
                ax.fill_between(x_pos, lo_ci, hi_ci, color=COLORS[model], alpha=alpha_fill)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(xlabels, fontsize=9.5)
        ax.set_xlabel(xlabel, fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        if metric == "dice":
            ax.set_ylim(0.0, 1.02)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=True,
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.94),
    )
    fig.suptitle(
        "Clinical Segmentation Robustness Across MRI Sensor Degradations (95% Bootstrap CI)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.86])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _get_hardware_telemetry(telemetry_json: Path | None) -> List[dict]:
    if telemetry_json is not None and telemetry_json.exists():
        return json.loads(telemetry_json.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        ("unet", BaselineUNet(in_channels=1, num_classes=3)),
        ("fourier", FourierSegNet(in_channels=1, num_classes=3)),
        ("hybrid", HybridTransUNet(in_channels=1, num_classes=3)),
    ]
    rows = []
    for key, mod in models:
        hw = benchmark_hardware(mod, device=device)
        hw["model"] = key
        rows.append(hw)
    return rows


def plot_fig2_pareto_efficiency(
    df_sum: pd.DataFrame, telemetry_rows: List[dict], out_path: Path
) -> None:
    """Severe-Corruption DSC (mean rician_0.30 & kspace_4x) vs Batch-1 Latency with VRAM/GFLOPs."""
    hw_map = {r["model"]: r for r in telemetry_rows}
    severe = df_sum[df_sum["test_condition"].isin(["rician_0.30", "kspace_4x"])]

    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=220)
    pareto_pts = []

    for model in MODELS:
        hw = hw_map[model]
        lat_ms = float(hw["latency_mean_ms"])
        gflops = float(hw["gflops"])
        vram = float(hw.get("peak_infer_vram_mb", 0.0))
        mem_metric = vram if vram > 0.0 else float(hw.get("peak_infer_rss_mb", 350.0))
        mem_label = f"{vram:.0f} MB VRAM" if vram > 0.0 else f"{mem_metric:.0f} MB RSS"
        bubble_size = max(180.0, mem_metric * 1.6)

        for train_mode, marker_alpha, edge_lw in (("clean", 0.55, 1.2), ("augmented", 0.95, 2.2)):
            sub = severe[(severe["model"] == model) & (severe["train_mode"] == train_mode)]
            if sub.empty:
                continue
            sev_dsc = float(sub["dice_mean"].mean())
            ax.scatter(
                lat_ms,
                sev_dsc,
                s=bubble_size,
                color=COLORS[model],
                alpha=marker_alpha,
                edgecolors="black",
                linewidths=edge_lw,
                zorder=4,
            )
            tag = "Clean" if train_mode == "clean" else "Aug"
            dy = 14 if train_mode == "augmented" else -24
            if model == "unet":
                ha_align, dx = "left", 10
            elif model == "hybrid":
                ha_align, dx = "right", -10
            else:
                ha_align, dx = "center", 0
            ax.annotate(
                f"{MODEL_DISPLAY[model]} ({tag})\nDSC={sev_dsc:.3f} | {gflops:.2f} GFLOPs | {mem_label}",
                (lat_ms, sev_dsc),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha_align,
                fontsize=8.2,
            )
            if train_mode == "augmented":
                pareto_pts.append((lat_ms, sev_dsc, model))

    # Trace non-dominated Pareto front across augmented models (min latency, max DSC)
    pareto_pts.sort(key=lambda x: x[0])
    front = []
    best_dsc = -1.0
    for lat_ms, dsc_v, m_name in pareto_pts:
        if dsc_v >= best_dsc:
            front.append((lat_ms, dsc_v))
            best_dsc = dsc_v
    if len(front) >= 2:
        ax.plot(
            [p[0] for p in front],
            [p[1] for p in front],
            linestyle="--",
            color="black",
            linewidth=1.5,
            label="Pareto Frontier (Augmented)",
            zorder=3,
        )

    ax.set_xlabel("Batch-1 Inference Latency (ms)  [lower is faster]", fontsize=10.5, fontweight="bold")
    ax.set_ylabel(r"Severe-Corruption DSC ($\sigma=0.30$ & $4\times$ k-Space)", fontsize=10.5, fontweight="bold")
    ax.set_title("Multi-Dimensional Clinical Robustness vs. Hardware Efficiency Pareto Frontier", fontsize=12, fontweight="bold", pad=12)
    ax.margins(x=0.14, y=0.20)
    ax.grid(True, linestyle="--", alpha=0.35)
    if len(front) >= 2:
        ax.legend(loc="best", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _radial_power_profile(weight_real: np.ndarray, weight_imag: np.ndarray, n_bins: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Compute radially averaged spectral power |W_real + i W_imag|^2 over normalized radius r in [0, 1]."""
    # shape: (1, C, fh, fw) where dim=-2 is fftshifted [-1, 1] and dim=-1 is rfft [0, 1]
    power = weight_real[0] ** 2 + weight_imag[0] ** 2  # (C, fh, fw)
    mean_power_2d = power.mean(axis=0)  # (fh, fw)
    fh, fw = mean_power_2d.shape
    fy = np.linspace(-1.0, 1.0, fh)[:, None]
    fx = np.linspace(0.0, 1.0, fw)[None, :]
    r = np.sqrt(fy**2 + fx**2) / np.sqrt(2.0)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    profile = np.zeros(n_bins, dtype=np.float64)
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (r >= edges[b]) & (r <= edges[b + 1])
        else:
            mask = (r >= edges[b]) & (r < edges[b + 1])
        profile[b] = float(mean_power_2d[mask].mean()) if mask.any() else np.nan
    return centers, profile


def plot_fig3_spectral_forensics(checkpoints_dir: Path, out_path: Path) -> None:
    """Extract learned FourierSegNet frequency masks (clean vs augmented) and plot radial power curves."""
    stages = ("enc1", "enc3", "bottleneck", "dec1")
    profiles: Dict[str, Dict[str, List[np.ndarray]]] = {
        "clean": {s: [] for s in stages},
        "augmented": {s: [] for s in stages},
    }
    radii = None

    dummy = torch.zeros(1, 1, 64, 64, dtype=torch.float32)
    for train_mode in ("clean", "augmented"):
        ckpts = sorted(checkpoints_dir.glob(f"fourier_{train_mode}_seed*_best.pt"))
        if not ckpts:
            raise FileNotFoundError(f"No FourierSegNet checkpoints found for {train_mode} in {checkpoints_dir}")
        for ckpt_p in ckpts:
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            model = FourierSegNet(in_channels=1, num_classes=3)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            with torch.no_grad():
                _, spec_weights = model(dummy, return_spectral_weights=True)
            for st in stages:
                wr = spec_weights[st]["weight_real"].detach().cpu().numpy()
                wi = spec_weights[st]["weight_imag"].detach().cpu().numpy()
                r_c, prof = _radial_power_profile(wr, wi, n_bins=10)
                radii = r_c
                profiles[train_mode][st].append(prof)

    assert radii is not None
    fig, axes = plt.subplots(1, len(stages), figsize=(15.5, 4.3), dpi=220, sharey=False)
    for ax, st in zip(axes, stages):
        for train_mode, color, ls in (("clean", "#1f77b4", "--"), ("augmented", "#d95f02", "-")):
            arr = np.vstack(profiles[train_mode][st])  # (n_seeds, n_bins)
            mean_p = np.nanmean(arr, axis=0)
            std_p = np.nanstd(arr, axis=0)
            label = "Zero-Shot Clean" if train_mode == "clean" else "Physics-Augmented"
            ax.plot(radii, mean_p, color=color, linestyle=ls, marker="o", linewidth=2.0, label=label)
            ax.fill_between(radii, mean_p - std_p, mean_p + std_p, color=color, alpha=0.15)
        ax.set_title(f"Stage: {st}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Normalized Radial Frequency $r$", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel(r"Mean Spectral Power $|W(f)|^2$", fontsize=10, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.03), fontsize=10)
    fig.suptitle(
        "Spectral Forensics: Learned 2D Radial Power Transfer Functions (Clean vs. Augmented FourierSegNet)",
        fontsize=12,
        fontweight="bold",
        y=1.10,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _overlay_contour_rgb(img_2d: np.ndarray, gt_fg: np.ndarray, pred_fg: np.ndarray) -> np.ndarray:
    """Create RGB image overlaying GT contour (green), Pred contour (red), Overlap contour (yellow)."""
    from scipy.ndimage import binary_erosion

    base = np.stack([img_2d, img_2d, img_2d], axis=-1).copy()
    gt_b = gt_fg ^ binary_erosion(gt_fg, structure=np.ones((3, 3), dtype=bool), border_value=0)
    pr_b = pred_fg ^ binary_erosion(pred_fg, structure=np.ones((3, 3), dtype=bool), border_value=0)

    only_gt = gt_b & (~pr_b)
    only_pr = pr_b & (~gt_b)
    both = gt_b & pr_b

    base[only_gt] = [0.0, 1.0, 0.0]   # Green: Ground Truth
    base[only_pr] = [1.0, 0.0, 0.0]   # Red: Prediction
    base[both] = [1.0, 1.0, 0.0]      # Yellow: Overlap
    return np.clip(base, 0.0, 1.0)


def _error_map_rgb(gt_fg: np.ndarray, pred_fg: np.ndarray) -> np.ndarray:
    """Render pixel-wise error map: TP=white, FN=green, FP=red, TN=black."""
    rgb = np.zeros((*gt_fg.shape, 3), dtype=np.float32)
    tp = gt_fg & pred_fg
    fn = gt_fg & (~pred_fg)
    fp = (~gt_fg) & pred_fg
    rgb[tp] = [0.85, 0.85, 0.85]
    rgb[fn] = [0.15, 0.85, 0.25]
    rgb[fp] = [0.95, 0.20, 0.20]
    return rgb


def plot_fig4_qualitative_boundary_overlays(
    df_pat: pd.DataFrame, checkpoints_dir: Path, out_path: Path
) -> None:
    """Qualitative segmentation overlay (GT green, Pred red, Overlap yellow) + pixel error maps."""
    # Pick challenging test patient with lowest severe-corruption mean DSC across clean runs
    sev = df_pat[df_pat["test_condition"].isin(["rician_0.30", "kspace_4x"])]
    worst_pid = str(sev.groupby("patient_id")["dice"].mean().idxmin())

    _, slice_index = prepare_patient_splits_and_index(split_seed=42)
    pat_records = [r for r in slice_index["test"] if r["patient_id"] == worst_pid]
    ds = ClinicalMRIDataset([pat_records[len(pat_records) // 2]], image_size=(256, 256), degradation=None)
    clean_img, gt_mask = ds[0]
    gt_fg = gt_mask.numpy() > 0

    models_loaded = {}
    for m_key, cls in (("unet", BaselineUNet), ("fourier", FourierSegNet), ("hybrid", HybridTransUNet)):
        ckpt_p = checkpoints_dir / f"{m_key}_clean_seed42_best.pt"
        if not ckpt_p.exists():
            ckpt_p = sorted(checkpoints_dir.glob(f"{m_key}_*_best.pt"))[0]
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        mod = cls(in_channels=1, num_classes=3)
        mod.load_state_dict(ckpt["model_state_dict"])
        mod.eval()
        models_loaded[m_key] = mod

    cond_specs = [
        ("Clean", ClinicalSensorDegradation(mode="clean", base_seed=42)),
        (r"Rician ($\sigma=0.30$)", ClinicalSensorDegradation(mode="rician", sigma=0.30, base_seed=42)),
        (r"k-Space ($4\times$)", ClinicalSensorDegradation(mode="kspace", downsample_factor=4, base_seed=42)),
    ]

    fig, axes = plt.subplots(3, 6, figsize=(16.5, 8.6), dpi=220)
    for row_idx, (cond_title, deg) in enumerate(cond_specs):
        deg_img = deg(clean_img, sample_idx=0)
        deg_np = deg_img.squeeze(0).numpy()

        for m_idx, m_key in enumerate(MODELS):
            with torch.no_grad():
                logits = models_loaded[m_key](deg_img.unsqueeze(0))
                pred_fg = (torch.argmax(logits, dim=1).squeeze(0).numpy() > 0)

            ov = _overlay_contour_rgb(deg_np, gt_fg, pred_fg)
            err = _error_map_rgb(gt_fg, pred_fg)

            ax_ov = axes[row_idx, m_idx * 2]
            ax_er = axes[row_idx, m_idx * 2 + 1]
            ax_ov.imshow(ov)
            ax_er.imshow(err)
            ax_ov.set_xticks([])
            ax_ov.set_yticks([])
            ax_er.set_xticks([])
            ax_er.set_yticks([])

            if row_idx == 0:
                ax_ov.set_title(f"{MODEL_DISPLAY[m_key]}\nContour Overlay", fontsize=9.5, fontweight="bold")
                ax_er.set_title(f"{MODEL_DISPLAY[m_key]}\nError Map", fontsize=9.5, fontweight="bold")
        axes[row_idx, 0].set_ylabel(cond_title, fontsize=10, fontweight="bold")

    fig.suptitle(
        f"Qualitative Boundary Overlays — Patient {worst_pid} (GT=Green, Pred=Red, Overlap=Yellow | Error: FP=Red, FN=Green)",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    patient_csv: Path,
    summary_csv: Path,
    checkpoints_dir: Path,
    out_dir: Path,
    telemetry_json: Path | None = None,
) -> List[Path]:
    for req in (patient_csv, summary_csv):
        if not req.exists():
            raise FileNotFoundError(
                f"Missing {req}. Execute `python experiments/run_all.py` first before generating paper figures."
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    df_pat = pd.read_csv(patient_csv)
    df_sum = pd.read_csv(summary_csv)
    telemetry_rows = _get_hardware_telemetry(telemetry_json)

    paths = [
        out_dir / "fig1_degradation_curves.png",
        out_dir / "fig2_pareto_efficiency.png",
        out_dir / "fig3_spectral_forensics.png",
        out_dir / "fig4_qualitative_boundary_overlays.png",
    ]
    plot_fig1_degradation_curves(df_pat, paths[0])
    plot_fig2_pareto_efficiency(df_sum, telemetry_rows, paths[1])
    plot_fig3_spectral_forensics(checkpoints_dir, paths[2])
    plot_fig4_qualitative_boundary_overlays(df_pat, checkpoints_dir, paths[3])
    for p in paths:
        print(f"Saved figure -> {p}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 4 publication figures.")
    parser.add_argument("--patient_csv", type=Path, default=Path("artifacts/logs/patient_level_results.csv"))
    parser.add_argument("--summary_csv", type=Path, default=Path("artifacts/logs/summary_results.csv"))
    parser.add_argument("--checkpoints_dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--out_dir", type=Path, default=Path("artifacts/figures"))
    parser.add_argument("--telemetry_json", type=Path, default=None)
    args = parser.parse_args()

    generate_all_figures(
        patient_csv=args.patient_csv,
        summary_csv=args.summary_csv,
        checkpoints_dir=args.checkpoints_dir,
        out_dir=args.out_dir,
        telemetry_json=args.telemetry_json,
    )


if __name__ == "__main__":
    main()
