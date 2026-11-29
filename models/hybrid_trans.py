"""Hybrid CNN-Swin segmentation architecture (HybridTransUNet) for spatial global context."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableResBlock(nn.Module):
    """Lightweight Depthwise Separable Residual block for high-resolution stages."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.InstanceNorm2d(in_ch, affine=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, groups=out_ch, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.main(x) + self.residual(x))


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Partition (B, H, W, C) into (B * n_windows, window_size * window_size, C)."""
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return windows.view(-1, window_size * window_size, c)


def window_reverse(
    windows: torch.Tensor, window_size: int, h: int, w: int
) -> torch.Tensor:
    """Reconstruct (B, H, W, C) from (B * n_windows, window_size * window_size, C)."""
    n_h = h // window_size
    n_w = w // window_size
    b = windows.shape[0] // (n_h * n_w)
    x = windows.view(b, n_h, n_w, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class WindowAttention2D(nn.Module):
    """Windowed Multi-Head Self-Attention with learnable 2D relative positional bias."""

    def __init__(self, dim: int, window_size: int = 8, num_heads: int = 4) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        n_rel = (2 * window_size - 1) * (2 * window_size - 1)
        self.relative_position_bias_table = nn.Parameter(torch.zeros(n_rel, num_heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # (2, ws, ws)
        coords_flat = coords.flatten(1)  # (2, ws*ws)
        rel_coords = coords_flat[:, :, None] - coords_flat[:, None, :]  # (2, N, N)
        rel_coords = rel_coords.permute(1, 2, 0).contiguous()  # (N, N, 2)
        rel_coords[:, :, 0] += window_size - 1
        rel_coords[:, :, 1] += window_size - 1
        rel_coords[:, :, 0] *= 2 * window_size - 1
        rel_pos_index = rel_coords.sum(-1)  # (N, N)
        self.register_buffer("relative_position_index", rel_pos_index, persistent=True)

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        bw, n, c = x.shape
        qkv = (
            self.qkv(x)
            .reshape(bw, n, 3, self.num_heads, c // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)

        attn = (q * self.scale) @ k.transpose(-2, -1)

        rel_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(n, n, -1)
        attn = attn + rel_bias.permute(2, 0, 1).unsqueeze(0).to(attn.dtype)

        if attn_mask is not None:
            n_win = attn_mask.shape[0]
            attn = attn.view(bw // n_win, n_win, self.num_heads, n, n)
            attn = attn + attn_mask.unsqueeze(1).unsqueeze(0).to(attn.dtype)
            attn = attn.view(-1, self.num_heads, n, n)

        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(bw, n, c)
        return self.proj(out)


class ConvFFN(nn.Module):
    """Convolutional feed-forward network preserving spatial inductive bias."""

    def __init__(self, dim: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden, kernel_size=1, bias=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, dim, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SwinConvBlock(nn.Module):
    """Windowed / Shifted-Window MHSA with 2D relative bias + InstanceNorm ConvFFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention2D(dim=dim, window_size=window_size, num_heads=num_heads)
        self.norm2 = nn.InstanceNorm2d(dim, affine=True)
        self.conv_ffn = ConvFFN(dim=dim, mlp_ratio=mlp_ratio)
        self._mask_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}

    def _get_attn_mask(
        self, hp: int, wp: int, shift_size: int, device: torch.device
    ) -> torch.Tensor:
        key = (hp, wp, str(device))
        if key in self._mask_cache:
            return self._mask_cache[key]

        ws = self.window_size
        img_mask = torch.zeros((1, hp, wp, 1), device=device, dtype=torch.float32)
        h_slices = (
            slice(0, -ws),
            slice(-ws, -shift_size),
            slice(-shift_size, None),
        )
        w_slices = (
            slice(0, -ws),
            slice(-ws, -shift_size),
            slice(-shift_size, None),
        )
        cnt = 0
        for h_s in h_slices:
            for w_s in w_slices:
                img_mask[:, h_s, w_s, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, ws).squeeze(-1)  # (nW, ws*ws)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(
            attn_mask == 0, 0.0
        )
        self._mask_cache[key] = attn_mask
        return attn_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        ws = self.window_size

        x_seq = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x_norm = self.norm1(x_seq)

        pad_b = (ws - h % ws) % ws
        pad_r = (ws - w % ws) % ws
        if pad_b > 0 or pad_r > 0:
            x_norm = F.pad(x_norm, (0, 0, 0, pad_r, 0, pad_b))
        hp, wp = x_norm.shape[1], x_norm.shape[2]

        effective_shift = self.shift_size if min(hp, wp) > ws else 0
        if effective_shift > 0:
            shifted = torch.roll(
                x_norm, shifts=(-effective_shift, -effective_shift), dims=(1, 2)
            )
            attn_mask = self._get_attn_mask(hp, wp, effective_shift, x.device)
        else:
            shifted = x_norm
            attn_mask = None

        windows = window_partition(shifted, ws)
        attn_windows = self.attn(windows, attn_mask=attn_mask)
        shifted_back = window_reverse(attn_windows, ws, hp, wp)

        if effective_shift > 0:
            unshifted = torch.roll(
                shifted_back, shifts=(effective_shift, effective_shift), dims=(1, 2)
            )
        else:
            unshifted = shifted_back

        if pad_b > 0 or pad_r > 0:
            unshifted = unshifted[:, :h, :w, :]

        x = x + unshifted.permute(0, 3, 1, 2).contiguous()
        x = x + self.conv_ffn(self.norm2(x))
        return x


class SwinConvStage(nn.Module):
    """Channel projection followed by W-MSA + SW-MSA SwinConvBlock pair."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        num_heads: int,
        window_size: int = 8,
        use_1x1_proj: bool = False,
    ) -> None:
        super().__init__()
        k = 1 if use_1x1_proj else 3
        p = 0 if use_1x1_proj else 1
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            SwinConvBlock(
                dim=out_ch, num_heads=num_heads, window_size=window_size, shift_size=0
            ),
            SwinConvBlock(
                dim=out_ch,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=window_size // 2,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.proj(x))


class HybridTransUNet(nn.Module):
    """Hybrid CNN + Shifted-Window Transformer U-Net calibrated within +/-5% of BaselineUNet."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 3,
        channels: Tuple[int, int, int, int, int] = (24, 48, 96, 144, 256),
        window_size: int = 8,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = channels

        # Stages 1 & 2: Lightweight depthwise separable residual encoder
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(c1, affine=True),
            nn.GELU(),
        )
        self.enc1 = DepthwiseSeparableResBlock(c1, c1)
        self.enc2 = DepthwiseSeparableResBlock(c1, c2)

        # Stages 3, 4 & Bottleneck: Windowed + Shifted-Window MHSA + ConvFFN
        self.enc3 = SwinConvStage(c2, c3, num_heads=4, window_size=window_size, use_1x1_proj=False)
        self.enc4 = SwinConvStage(c3, c4, num_heads=6, window_size=window_size, use_1x1_proj=False)
        self.bottleneck = SwinConvStage(
            c4, c5, num_heads=8, window_size=window_size, use_1x1_proj=False
        )

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Decoder
        self.dec4 = SwinConvStage(
            c5 + c4, c4, num_heads=6, window_size=window_size, use_1x1_proj=True
        )
        self.dec3 = SwinConvStage(
            c4 + c3, c3, num_heads=4, window_size=window_size, use_1x1_proj=True
        )
        self.dec2 = DepthwiseSeparableResBlock(c3 + c2, c2)
        self.dec1 = DepthwiseSeparableResBlock(c2 + c1, c1)

        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(
            torch.cat(
                [F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False), e4],
                dim=1,
            )
        )
        d3 = self.dec3(
            torch.cat(
                [F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3],
                dim=1,
            )
        )
        d2 = self.dec2(
            torch.cat(
                [F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2],
                dim=1,
            )
        )
        d1 = self.dec1(
            torch.cat(
                [F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1],
                dim=1,
            )
        )
        return self.head(d1)
