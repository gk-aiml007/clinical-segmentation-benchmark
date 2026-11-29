"""AMP-safe frequency-domain global-context segmentation architecture (FourierSegNet)."""

from __future__ import annotations

from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralGlobalMixingBlock(nn.Module):
    """Factorized Spectral + Local Depthwise mixing block with PreNorm, LayerScale, and MLP."""

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 2.0,
        filter_size: Tuple[int, int] = (16, 9),
        layer_scale_init: float = 1e-4,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.filter_h, self.filter_w = filter_size

        self.norm1 = nn.InstanceNorm2d(dim, affine=True)
        self.local_dw = nn.Conv2d(
            dim, dim, kernel_size=3, padding=1, groups=dim, bias=False
        )

        # Radial frequency decay initialization around centered DC (h//2, 0) in half-plane rfft2
        fy = torch.linspace(-1.0, 1.0, self.filter_h).view(self.filter_h, 1)
        fx = torch.linspace(0.0, 1.0, self.filter_w).view(1, self.filter_w)
        radial_dist = torch.sqrt(fy**2 + fx**2)
        decay = torch.exp(-1.5 * radial_dist).view(1, 1, self.filter_h, self.filter_w)

        w_real_init = decay.repeat(1, dim, 1, 1)
        w_imag_init = 0.02 * decay * torch.randn(1, dim, self.filter_h, self.filter_w)
        self.weight_real = nn.Parameter(w_real_init)
        self.weight_imag = nn.Parameter(w_imag_init)

        self.fusion = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.gamma1 = nn.Parameter(torch.full((1, dim, 1, 1), layer_scale_init))

        hidden_dim = int(dim * mlp_ratio)
        self.norm2 = nn.InstanceNorm2d(dim, affine=True)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, kernel_size=1),
        )
        self.gamma2 = nn.Parameter(torch.full((1, dim, 1, 1), layer_scale_init))

    def _spectral_filter(self, x_norm: torch.Tensor) -> torch.Tensor:
        orig_dtype = x_norm.dtype
        _, _, h, w = x_norm.shape

        with (
            torch.amp.autocast("cuda", enabled=False),
            torch.amp.autocast("cpu", enabled=False),
        ):
            x_fp32 = x_norm.float()
            x_fft = torch.fft.rfft2(x_fp32, norm="ortho")
            x_fft_shifted = torch.fft.fftshift(x_fft, dim=-2)

            freq_h, freq_w = x_fft_shifted.shape[-2], x_fft_shifted.shape[-1]
            w_real = F.interpolate(
                self.weight_real.float(),
                size=(freq_h, freq_w),
                mode="bilinear",
                align_corners=False,
            )
            w_imag = F.interpolate(
                self.weight_imag.float(),
                size=(freq_h, freq_w),
                mode="bilinear",
                align_corners=False,
            )
            spectral_mask = torch.complex(w_real, w_imag)
            x_fft_filtered = torch.fft.ifftshift(x_fft_shifted * spectral_mask, dim=-2)
            x_spatial = torch.fft.irfft2(x_fft_filtered, s=(h, w), norm="ortho")

        return x_spatial.to(orig_dtype)

    def forward(
        self, x: torch.Tensor, return_spectral_weights: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        x_norm = self.norm1(x)
        global_feat = self._spectral_filter(x_norm)
        local_feat = self.local_dw(x_norm)
        mixed = self.fusion(global_feat + local_feat)
        x = x + self.gamma1 * mixed

        x = x + self.gamma2 * self.mlp(self.norm2(x))

        if return_spectral_weights:
            return x, {
                "weight_real": self.weight_real,
                "weight_imag": self.weight_imag,
            }
        return x


class FourierStage(nn.Module):
    """Channel projection Conv3x3 -> InstanceNorm2d -> GELU followed by SpectralGlobalMixingBlock."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.GELU(),
        )
        self.mixer = SpectralGlobalMixingBlock(dim=out_ch)

    def forward(
        self, x: torch.Tensor, return_spectral_weights: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        h = self.proj(x)
        return self.mixer(h, return_spectral_weights=return_spectral_weights)


class FourierSegNet(nn.Module):
    """4-stage frequency-domain U-Net calibrated within +/-5% of BaselineUNet."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 3,
        base_channels: int = 20,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        self.enc1 = FourierStage(in_channels, c1)
        self.enc2 = FourierStage(c1, c2)
        self.enc3 = FourierStage(c2, c3)
        self.enc4 = FourierStage(c3, c4)
        self.bottleneck = FourierStage(c4, c5)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.dec4 = FourierStage(c5 + c4, c4)
        self.dec3 = FourierStage(c4 + c3, c3)
        self.dec2 = FourierStage(c3 + c2, c2)
        self.dec1 = FourierStage(c2 + c1, c1)

        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(
        self, x: torch.Tensor, return_spectral_weights: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Dict[str, torch.Tensor]]]]:
        weights: Dict[str, Dict[str, torch.Tensor]] = {}

        def _run(name: str, stage: FourierStage, inp: torch.Tensor) -> torch.Tensor:
            if return_spectral_weights:
                out, w = stage(inp, return_spectral_weights=True)
                weights[name] = w
                return out
            return stage(inp, return_spectral_weights=False)

        e1 = _run("enc1", self.enc1, x)
        e2 = _run("enc2", self.enc2, self.pool(e1))
        e3 = _run("enc3", self.enc3, self.pool(e2))
        e4 = _run("enc4", self.enc4, self.pool(e3))
        b = _run("bottleneck", self.bottleneck, self.pool(e4))

        d4_up = F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = _run("dec4", self.dec4, torch.cat([d4_up, e4], dim=1))

        d3_up = F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = _run("dec3", self.dec3, torch.cat([d3_up, e3], dim=1))

        d2_up = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = _run("dec2", self.dec2, torch.cat([d2_up, e2], dim=1))

        d1_up = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = _run("dec1", self.dec1, torch.cat([d1_up, e1], dim=1))

        logits = self.head(d1)
        if return_spectral_weights:
            return logits, weights
        return logits
