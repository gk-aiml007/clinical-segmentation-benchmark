"""Reference 4-stage residual convolutional U-Net with InstanceNorm2d and bilinear upsampling."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class ResidualDoubleConv(nn.Module):
    """Conv3x3 -> InstanceNorm2d -> GELU -> Conv3x3 -> InstanceNorm2d + Residual1x1 -> GELU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.main(x) + self.residual(x))


class BaselineUNet(nn.Module):
    """4-stage residual U-Net calibrated near 2.5M trainable parameters."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 3,
        base_channels: int = 18,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        self.enc1 = ResidualDoubleConv(in_channels, c1)
        self.enc2 = ResidualDoubleConv(c1, c2)
        self.enc3 = ResidualDoubleConv(c2, c3)
        self.enc4 = ResidualDoubleConv(c3, c4)
        self.bottleneck = ResidualDoubleConv(c4, c5)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.dec4 = ResidualDoubleConv(c5 + c4, c4)
        self.dec3 = ResidualDoubleConv(c4 + c3, c3)
        self.dec2 = ResidualDoubleConv(c3 + c2, c2)
        self.dec1 = ResidualDoubleConv(c2 + c1, c1)

        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.upsample(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.upsample(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.upsample(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.upsample(d2), e1], dim=1))
        return self.head(d1)


def get_model_summary(model: nn.Module) -> Dict[str, object]:
    """Return exact parameter counts, compute layer depth, and normalization layer count."""
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    layer_depth = sum(
        1
        for m in model.modules()
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear))
    )
    norm_layers = sum(
        1
        for m in model.modules()
        if isinstance(m, (nn.InstanceNorm2d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm))
    )
    return {
        "model_name": model.__class__.__name__,
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "layer_depth": int(layer_depth),
        "norm_layers": int(norm_layers),
    }
