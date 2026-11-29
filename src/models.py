"""Iso-parameter segmentation architectures (target: 2.5M +/- 0.25M trainable params)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_PARAMS_MIN = 2_250_000
TARGET_PARAMS_MAX = 2_750_000
MODEL_NAMES = ("BaselineUNet", "FourierSegNet", "HybridTransUNet")


class DoubleConv(nn.Module):
    """Standard two-layer 3x3 Conv-BN-ReLU block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BaselineUNet(nn.Module):
    """4-level spatial convolutional U-Net (~2.46M parameters)."""

    def __init__(self, in_channels: int = 1, num_classes: int = 3, base_ch: int = 18) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16

        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.bottleneck = DoubleConv(c4, c5)

        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c5, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c4, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c3, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c2, c1)

        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class SpectralConv2d(nn.Module):
    """2D Fourier spectral convolution using real float32 weights for CPU stability."""

    def __init__(self, in_ch: int, out_ch: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_ch * out_ch) ** 0.5
        self.w1_real = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w1_imag = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w2_real = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w2_imag = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))

    @staticmethod
    def _compl_mul2d(
        a_real: torch.Tensor,
        a_imag: torch.Tensor,
        w_real: torch.Tensor,
        w_imag: torch.Tensor,
    ) -> torch.Tensor:
        real = torch.einsum("bixy,ioxy->boxy", a_real, w_real) - torch.einsum(
            "bixy,ioxy->boxy", a_imag, w_imag
        )
        imag = torch.einsum("bixy,ioxy->boxy", a_real, w_imag) + torch.einsum(
            "bixy,ioxy->boxy", a_imag, w_real
        )
        return torch.complex(real, imag)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")

        m1 = min(self.modes1, h // 2)
        m2 = min(self.modes2, x_ft.shape[-1])

        out_ft = torch.zeros(
            b, self.out_ch, h, x_ft.shape[-1], dtype=torch.cfloat, device=x.device
        )
        top = x_ft[:, :, :m1, :m2]
        out_ft[:, :, :m1, :m2] = self._compl_mul2d(
            top.real,
            top.imag,
            self.w1_real[:, :, :m1, :m2],
            self.w1_imag[:, :, :m1, :m2],
        )
        bot = x_ft[:, :, -m1:, :m2]
        out_ft[:, :, -m1:, :m2] = self._compl_mul2d(
            bot.real,
            bot.imag,
            self.w2_real[:, :, :m1, :m2],
            self.w2_imag[:, :, :m1, :m2],
        )
        return torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")


class FourierBlock(nn.Module):
    """Combined global SpectralConv2d + local 1x1 bypass + 3x3 refinement."""

    def __init__(self, in_ch: int, out_ch: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        self.spectral = SpectralConv2d(out_ch, out_ch, modes1, modes2)
        self.bypass = nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        y = self.spectral(h) + self.bypass(h)
        return self.act(self.norm(y))


class FourierSegNet(nn.Module):
    """Spectral-spatial U-Net incorporating 2D Fourier Neural Operator layers (~2.51M params)."""

    def __init__(self, in_channels: int = 1, num_classes: int = 3, base_ch: int = 13) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        self.enc1 = FourierBlock(in_channels, c1, modes1=12, modes2=12)
        self.enc2 = FourierBlock(c1, c2, modes1=10, modes2=10)
        self.enc3 = FourierBlock(c2, c3, modes1=6, modes2=6)
        self.bottleneck = FourierBlock(c3, c4, modes1=4, modes2=4)

        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = FourierBlock(c4, c3, modes1=6, modes2=6)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = FourierBlock(c3, c2, modes1=10, modes2=10)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = FourierBlock(c2, c1, modes1=12, modes2=12)

        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class HybridTransUNet(nn.Module):
    """3-stage CNN encoder + 8x8 Transformer bottleneck + skip-connected CNN decoder (~2.50M params)."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 3,
        base_ch: int = 32,
        d_model: int = 168,
        nhead: int = 8,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4

        self.enc1 = DoubleConv(in_channels, c1)  # 64 -> 64
        self.enc2 = DoubleConv(c1, c2)           # 32 -> 32
        self.enc3 = DoubleConv(c2, c3)           # 16 -> 16
        self.pool = nn.MaxPool2d(2)

        self.to_tokens = nn.Sequential(
            nn.Conv2d(c3, d_model, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, 64, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.post_norm = nn.LayerNorm(d_model)

        self.up3 = nn.ConvTranspose2d(d_model, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c1 * 2, c1)

        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        t_in = self.to_tokens(self.pool(e3))  # (B, d_model, 8, 8)
        b, d, h, w = t_in.shape
        tokens = t_in.flatten(2).transpose(1, 2) + self.pos_embed  # (B, 64, d_model)
        tokens = self.post_norm(self.transformer(tokens))
        b_feat = tokens.transpose(1, 2).reshape(b, d, h, w)

        d3 = self.dec3(torch.cat([self.up3(b_feat), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(name: str, in_channels: int = 1, num_classes: int = 3) -> nn.Module:
    """Instantiate one of the 3 benchmark architectures by name."""
    if name == "BaselineUNet":
        return BaselineUNet(in_channels=in_channels, num_classes=num_classes)
    if name == "FourierSegNet":
        return FourierSegNet(in_channels=in_channels, num_classes=num_classes)
    if name == "HybridTransUNet":
        return HybridTransUNet(in_channels=in_channels, num_classes=num_classes)
    raise ValueError(f"Unknown architecture '{name}'. Expected one of {MODEL_NAMES}")


def audit_models() -> Dict[str, dict]:
    """Verify shape, gradient flow, and 2.5M +/- 0.25M parameter budget for all 3 models."""
    audit: Dict[str, dict] = {}
    x = torch.randn(2, 1, 64, 64)

    for name in MODEL_NAMES:
        model = build_model(name)
        model.train()
        params = count_parameters(model)
        assert TARGET_PARAMS_MIN <= params <= TARGET_PARAMS_MAX, (
            f"{name} params={params} outside [{TARGET_PARAMS_MIN}, {TARGET_PARAMS_MAX}]"
        )
        out = model(x)
        assert out.shape == (2, 3, 64, 64), f"{name} unexpected output shape {out.shape}"
        loss = out.sum()
        loss.backward()
        grad_ok = all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.requires_grad
        )
        assert grad_ok, f"{name} produced non-finite or missing gradients"

        audit[name] = {
            "trainable_params": params,
            "target_min": TARGET_PARAMS_MIN,
            "target_max": TARGET_PARAMS_MAX,
            "within_budget": True,
            "output_shape": list(out.shape),
            "backward_grad_ok": grad_ok,
        }

    out_path = Path("results/model_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main() -> None:
    audit = audit_models()
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
