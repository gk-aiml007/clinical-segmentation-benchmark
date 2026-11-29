"""Physics-accurate MRI sensor degradation engine (Rician noise + k-space truncation/PSF)."""

from __future__ import annotations

import math
from typing import Literal

import torch
from scipy.signal.windows import tukey

DegradationMode = Literal["clean", "rician", "kspace", "combined"]


class ClinicalSensorDegradation:
    """Deterministic MRI sensor degradation transform preserving a strict [0.0, 1.0] contract."""

    VALID_MODES = ("clean", "rician", "kspace", "combined")

    def __init__(
        self,
        mode: DegradationMode = "clean",
        sigma: float = 0.0,
        downsample_factor: int = 1,
        base_seed: int = 42,
        tukey_alpha: float = 0.25,
        psf_sigma_scale: float = 0.25,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Expected one of {self.VALID_MODES}.")
        if sigma < 0.0:
            raise ValueError(f"Rician noise sigma must be >= 0.0, got {sigma}.")
        if downsample_factor < 1:
            raise ValueError(f"downsample_factor must be >= 1, got {downsample_factor}.")

        self.mode = mode
        self.sigma = float(sigma)
        self.downsample_factor = int(downsample_factor)
        self.base_seed = int(base_seed)
        self.tukey_alpha = float(tukey_alpha)
        self.psf_sigma_scale = float(psf_sigma_scale)

    def apply_rician_noise(
        self, img: torch.Tensor, sigma: float, sample_idx: int = 0
    ) -> torch.Tensor:
        """Apply deterministic complex quadrature Gaussian noise yielding Rician magnitude noise."""
        if sigma <= 0.0:
            return torch.clamp(img, 0.0, 1.0)

        gen = torch.Generator(device=img.device).manual_seed(self.base_seed + int(sample_idx))
        n1 = torch.randn(img.shape, generator=gen, device=img.device, dtype=img.dtype) * float(sigma)
        n2 = torch.randn(img.shape, generator=gen, device=img.device, dtype=img.dtype) * float(sigma)
        noisy = torch.sqrt((img + n1) ** 2 + n2 ** 2)
        return torch.clamp(noisy, 0.0, 1.0)

    def _build_kspace_filter(
        self, height: int, width: int, k: int, device: torch.device
    ) -> torch.Tensor:
        """Construct centered 2D Tukey 1/k truncation mask multiplied by Gaussian PSF OTF."""
        win_h = max(2, height // k)
        win_w = max(2, width // k)

        tukey_h = torch.tensor(
            tukey(win_h, alpha=self.tukey_alpha), dtype=torch.float32, device=device
        )
        tukey_w = torch.tensor(
            tukey(win_w, alpha=self.tukey_alpha), dtype=torch.float32, device=device
        )
        # Ensure DC center stays strictly 1.0 even for tiny windows
        if tukey_h.max() > 0:
            tukey_h = tukey_h / tukey_h.max()
        if tukey_w.max() > 0:
            tukey_w = tukey_w / tukey_w.max()

        mask_2d = torch.zeros((height, width), dtype=torch.float32, device=device)
        y0 = height // 2 - win_h // 2
        x0 = width // 2 - win_w // 2
        mask_2d[y0 : y0 + win_h, x0 : x0 + win_w] = torch.outer(tukey_h, tukey_w)

        fy = (torch.arange(height, dtype=torch.float32, device=device) - (height // 2)) / height
        fx = (torch.arange(width, dtype=torch.float32, device=device) - (width // 2)) / width
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        psf_sigma = self.psf_sigma_scale * float(k)
        gaussian_otf = torch.exp(-2.0 * (math.pi**2) * (psf_sigma**2) * (yy**2 + xx**2))
        return mask_2d * gaussian_otf

    def apply_kspace_truncation(self, img: torch.Tensor, k: int) -> torch.Tensor:
        """Simulate MRI scanner low-resolution acquisition via 2D k-space truncation and Gaussian PSF."""
        if k <= 1:
            return torch.clamp(img, 0.0, 1.0)

        h, w = img.shape[-2], img.shape[-1]
        kspace = torch.fft.fftshift(torch.fft.fft2(img.to(torch.float32), dim=(-2, -1)), dim=(-2, -1))
        filt = self._build_kspace_filter(h, w, int(k), img.device)
        while filt.ndim < kspace.ndim:
            filt = filt.unsqueeze(0)

        kspace_filtered = kspace * filt
        recon = torch.fft.ifft2(
            torch.fft.ifftshift(kspace_filtered, dim=(-2, -1)), dim=(-2, -1)
        ).abs()
        return torch.clamp(recon, 0.0, 1.0).to(torch.float32)

    def __call__(self, img: torch.Tensor, sample_idx: int = 0) -> torch.Tensor:
        """Apply configured deterministic physics degradation and enforce [0.0, 1.0] float32 contract."""
        out = torch.clamp(img.to(torch.float32), 0.0, 1.0)

        if self.mode == "clean":
            return out
        if self.mode == "rician":
            return self.apply_rician_noise(out, self.sigma, sample_idx=sample_idx)
        if self.mode == "kspace":
            return self.apply_kspace_truncation(out, self.downsample_factor)
        if self.mode == "combined":
            out = self.apply_kspace_truncation(out, self.downsample_factor)
            out = self.apply_rician_noise(out, self.sigma, sample_idx=sample_idx)
            return out

        raise RuntimeError(f"Unhandled degradation mode: {self.mode}")
