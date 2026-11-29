"""Forward/backward gradient flow and parameter budget tests for BaselineUNet."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from models.baseline_unet import BaselineUNet, get_model_summary


def test_baseline_unet_budget_and_gradients() -> None:
    cfg = yaml.safe_load(Path("configs/experiment_config.yaml").read_text(encoding="utf-8"))
    in_channels = int(cfg["data"]["in_channels"])
    num_classes = int(cfg["data"]["num_classes"])
    target_budget = int(cfg["model"]["target_param_budget"])
    tol = float(cfg["model"]["param_tolerance_frac"])
    min_params = int(target_budget * (1.0 - tol))
    max_params = int(target_budget * (1.0 + tol))

    model = BaselineUNet(in_channels=in_channels, num_classes=num_classes)
    summary = get_model_summary(model)
    print(f"\n[BaselineUNet Summary] {summary}")

    assert min_params <= summary["trainable_params"] <= max_params, (
        f"trainable_params={summary['trainable_params']} outside [{min_params}, {max_params}]"
    )
    assert summary["layer_depth"] > 0

    model.train()
    x = torch.randn(2, in_channels, 256, 256, dtype=torch.float32, requires_grad=True)
    out = model(x)
    assert out.shape == (2, num_classes, 256, 256)
    assert torch.isfinite(out).all()

    loss = out.square().mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

    print(
        f"[BaselineUNet Forward/Backward] out_shape={tuple(out.shape)}, "
        f"loss={float(loss.item()):.6f}, all gradients finite."
    )
