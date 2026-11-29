"""Mixed-precision AMP, non-square odd-shape, and parameter parity tests for FourierSegNet."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from models.baseline_unet import BaselineUNet, get_model_summary
from models.fourier_seg import FourierSegNet


def _load_data_cfg() -> tuple[int, int, int, float]:
    cfg = yaml.safe_load(Path("configs/experiment_config.yaml").read_text(encoding="utf-8"))
    return (
        int(cfg["data"]["in_channels"]),
        int(cfg["data"]["num_classes"]),
        int(cfg["model"]["target_param_budget"]),
        float(cfg["model"]["param_tolerance_frac"]),
    )


def test_fourier_seg_param_parity() -> None:
    in_ch, num_classes, target_budget, tol = _load_data_cfg()
    ref = BaselineUNet(in_channels=in_ch, num_classes=num_classes)
    model = FourierSegNet(in_channels=in_ch, num_classes=num_classes)

    ref_sum = get_model_summary(ref)
    mod_sum = get_model_summary(model)

    ref_params = int(ref_sum["trainable_params"])
    mod_params = int(mod_sum["trainable_params"])
    rel_diff = (mod_params - ref_params) / ref_params

    print(f"\n[BaselineUNet Summary] {ref_sum}")
    print(f"[FourierSegNet Summary] {mod_sum}")
    print(f"[Parameter Parity] diff={mod_params - ref_params:+d} ({rel_diff * 100:+.2f}% vs BaselineUNet)")

    assert abs(rel_diff) <= 0.05, f"FourierSegNet params {mod_params} deviate >5% from {ref_params}"
    min_budget = int(target_budget * (1.0 - tol))
    max_budget = int(target_budget * (1.0 + tol))
    assert min_budget <= mod_params <= max_budget


def test_fourier_seg_amp_and_spectral_weights() -> None:
    in_ch, num_classes, _, _ = _load_data_cfg()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FourierSegNet(in_channels=in_ch, num_classes=num_classes).to(device)
    model.train()

    # Test requested torch.amp.autocast('cuda') path (plus CPU bfloat16 autocast when on CPU)
    x = torch.randn(2, in_ch, 256, 256, device=device, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda"):
        logits, spec_weights = model(x, return_spectral_weights=True)
        loss = logits.square().mean()

    assert logits.shape == (2, num_classes, 256, 256)
    assert torch.isfinite(logits).all()
    assert len(spec_weights) == 9
    for stage_name, w_dict in spec_weights.items():
        assert torch.isfinite(w_dict["weight_real"]).all(), f"Non-finite weight_real in {stage_name}"
        assert torch.isfinite(w_dict["weight_imag"]).all(), f"Non-finite weight_imag in {stage_name}"

    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"

    if not torch.cuda.is_available():
        model.zero_grad(set_to_none=True)
        x_cpu = torch.randn(2, in_ch, 256, 256, dtype=torch.float32, requires_grad=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            logits_bf16 = model(x_cpu)
            loss_bf16 = logits_bf16.float().square().mean()
        assert logits_bf16.shape == (2, num_classes, 256, 256)
        assert torch.isfinite(logits_bf16).all()
        loss_bf16.backward()
        assert x_cpu.grad is not None and torch.isfinite(x_cpu.grad).all()

    print("\n[FourierSegNet AMP] Forward/backward and return_spectral_weights verified cleanly.")


def test_fourier_seg_odd_nonsquare_shape() -> None:
    in_ch, num_classes, _, _ = _load_data_cfg()
    model = FourierSegNet(in_channels=in_ch, num_classes=num_classes)
    model.train()

    x = torch.randn(2, in_ch, 129, 193, dtype=torch.float32, requires_grad=True)
    out = model(x)
    assert out.shape == (2, num_classes, 129, 193)
    assert torch.isfinite(out).all()

    loss = out.square().mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad on odd shape for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on odd shape for {name}"

    print(f"\n[FourierSegNet Odd Shape] (2, 1, 129, 193) -> {tuple(out.shape)} verified cleanly.")
