"""Deterministic 14-condition MRI physics degradation engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class ConditionSpec:
    name: str
    family: str
    severity: str
    params: Dict[str, float]


CONDITIONS: List[ConditionSpec] = [
    ConditionSpec("clean", "clean", "none", {}),
    ConditionSpec("rician_noise_low", "rician_noise", "low", {"sigma": 0.05}),
    ConditionSpec("rician_noise_mid", "rician_noise", "mid", {"sigma": 0.10}),
    ConditionSpec("rician_noise_high", "rician_noise", "high", {"sigma": 0.18}),
    ConditionSpec("kspace_motion_low", "kspace_motion", "low", {"phase_std": 0.25, "frac": 0.20}),
    ConditionSpec("kspace_motion_mid", "kspace_motion", "mid", {"phase_std": 0.55, "frac": 0.35}),
    ConditionSpec("kspace_motion_high", "kspace_motion", "high", {"phase_std": 0.95, "frac": 0.50}),
    ConditionSpec("bias_field_low", "bias_field", "low", {"strength": 0.25}),
    ConditionSpec("bias_field_mid", "bias_field", "mid", {"strength": 0.50}),
    ConditionSpec("bias_field_high", "bias_field", "high", {"strength": 0.85}),
    ConditionSpec("kspace_undersamp_low", "kspace_undersamp", "low", {"keep_frac": 0.55}),
    ConditionSpec("kspace_undersamp_mid", "kspace_undersamp", "mid", {"keep_frac": 0.35}),
    ConditionSpec("kspace_undersamp_high", "kspace_undersamp", "high", {"keep_frac": 0.20}),
    ConditionSpec(
        "combined_clinical_stress",
        "combined_stress",
        "high",
        {"bias_strength": 0.35, "motion_phase_std": 0.35, "motion_frac": 0.25, "rician_sigma": 0.08},
    ),
]

CONDITION_MAP: Dict[str, ConditionSpec] = {c.name: c for c in CONDITIONS}
CONDITION_INDEX: Dict[str, int] = {c.name: i for i, c in enumerate(CONDITIONS)}
BASE_PHYSICS_SEED = 12345


def apply_rician_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Apply complex quadrature Gaussian noise yielding magnitude Rician noise."""
    n_real = rng.normal(0.0, sigma, size=img.shape)
    n_imag = rng.normal(0.0, sigma, size=img.shape)
    out = np.sqrt((img + n_real) ** 2 + n_imag**2)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_kspace_motion(
    img: np.ndarray, phase_std: float, frac: float, rng: np.random.Generator
) -> np.ndarray:
    """Apply phase-encode line phase corruption in k-space to simulate patient motion ghosting."""
    h, _ = img.shape
    kspace = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
    center = h // 2
    candidate_lines = np.array([y for y in range(h) if abs(y - center) > 2], dtype=int)
    n_corrupt = max(1, int(round(frac * len(candidate_lines))))
    corrupted = rng.choice(candidate_lines, size=min(n_corrupt, len(candidate_lines)), replace=False)
    phases = rng.normal(0.0, phase_std, size=len(corrupted))
    kspace[corrupted, :] *= np.exp(1j * phases)[:, None]
    out = np.abs(np.fft.ifft2(np.fft.ifftshift(kspace)))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_bias_field(img: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Apply smooth 2D multiplicative B1 bias field modulation."""
    h, w = img.shape
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float64),
        np.linspace(-1.0, 1.0, w, dtype=np.float64),
        indexing="ij",
    )
    c1, c2, c3, c4, c5 = rng.normal(0.0, 1.0, size=5)
    field_raw = c1 * xx + c2 * yy + c3 * (xx**2 - yy**2) + c4 * (xx * yy) + c5 * (xx**2 + yy**2 - 0.5)
    max_abs = float(np.max(np.abs(field_raw)))
    if max_abs > 1e-8:
        field_raw = field_raw / max_abs
    bias = np.exp(strength * field_raw)
    out = img.astype(np.float64) * bias
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_kspace_undersampling(
    img: np.ndarray, keep_frac: float, rng: np.random.Generator
) -> np.ndarray:
    """Simulate accelerated Cartesian k-space undersampling with retained central ACS band."""
    h, _ = img.shape
    kspace = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
    total_keep = max(4, int(round(keep_frac * h)))
    acs_half = max(2, int(round(total_keep * 0.22)))
    center = h // 2

    mask = np.zeros(h, dtype=np.float64)
    lo = max(0, center - acs_half)
    hi = min(h, center + acs_half + 1)
    mask[lo:hi] = 1.0

    remaining_keep = max(0, total_keep - int(mask.sum()))
    outer_lines = np.where(mask == 0.0)[0]
    if remaining_keep > 0 and len(outer_lines) > 0:
        chosen = rng.choice(outer_lines, size=min(remaining_keep, len(outer_lines)), replace=False)
        mask[chosen] = 1.0

    kspace_sub = kspace * mask[:, None]
    out = np.abs(np.fft.ifft2(np.fft.ifftshift(kspace_sub)))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_condition(
    img_2d: np.ndarray,
    condition_name: str,
    slice_idx: int = 0,
    base_seed: int = BASE_PHYSICS_SEED,
) -> np.ndarray:
    """Deterministically apply a named MRI physics degradation to a 2D slice in [0, 1]."""
    if condition_name not in CONDITION_MAP:
        raise ValueError(f"Unknown condition '{condition_name}'. Valid: {list(CONDITION_MAP)}")

    spec = CONDITION_MAP[condition_name]
    cond_idx = CONDITION_INDEX[condition_name]
    rng = np.random.default_rng(base_seed + cond_idx * 100_000 + int(slice_idx))
    img = np.asarray(img_2d, dtype=np.float32)

    if spec.family == "clean":
        return img.copy()
    if spec.family == "rician_noise":
        return apply_rician_noise(img, spec.params["sigma"], rng)
    if spec.family == "kspace_motion":
        return apply_kspace_motion(img, spec.params["phase_std"], spec.params["frac"], rng)
    if spec.family == "bias_field":
        return apply_bias_field(img, spec.params["strength"], rng)
    if spec.family == "kspace_undersamp":
        return apply_kspace_undersampling(img, spec.params["keep_frac"], rng)
    if spec.family == "combined_stress":
        out = apply_bias_field(img, spec.params["bias_strength"], rng)
        out = apply_kspace_motion(
            out, spec.params["motion_phase_std"], spec.params["motion_frac"], rng
        )
        out = apply_rician_noise(out, spec.params["rician_sigma"], rng)
        return out
    raise RuntimeError(f"Unhandled family: {spec.family}")


def degrade_dataset(
    images: np.ndarray,
    condition_name: str,
    base_seed: int = BASE_PHYSICS_SEED,
) -> np.ndarray:
    """Apply a physics degradation deterministically across a stack of 2D slices (N, H, W)."""
    out = np.empty_like(images, dtype=np.float32)
    for i in range(len(images)):
        out[i] = apply_condition(images[i], condition_name, slice_idx=i, base_seed=base_seed)
    return out


def save_degradation_grid(sample_img: np.ndarray, out_path: Path) -> None:
    """Save a 2x7 grid visualizing a single slice across all 14 physics conditions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 7, figsize=(17.5, 6.4), dpi=160)
    for idx, spec in enumerate(CONDITIONS):
        ax = axes[idx // 7, idx % 7]
        degraded = apply_condition(sample_img, spec.name, slice_idx=0)
        ax.imshow(degraded, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(spec.name.replace("_", "\n"), fontsize=8.5, pad=6)
        ax.axis("off")

    fig.suptitle(
        "MRI Physics Degradation Engine — 14 Conditioning States",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(hspace=0.42, wspace=0.08, top=0.86)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    from src.dataset import load_cached_splits

    splits = load_cached_splits()
    X_test, _, _ = splits["test"]
    out_path = Path("results/figures/degradation_examples.png")
    save_degradation_grid(X_test[len(X_test) // 2], out_path)
    print(f"Saved degradation verification grid to {out_path}")


if __name__ == "__main__":
    main()
