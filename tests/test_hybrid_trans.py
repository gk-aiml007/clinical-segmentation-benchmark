"""Mixed-precision AMP, gradient sanity, and unified iso-parameter table tests for HybridTransUNet."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from models import BaselineUNet, FourierSegNet, HybridTransUNet, get_model_summary


def _load_cfg() -> tuple[int, int, int, float]:
    cfg = yaml.safe_load(Path("configs/experiment_config.yaml").read_text(encoding="utf-8"))
    return (
        int(cfg["data"]["in_channels"]),
        int(cfg["data"]["num_classes"]),
        int(cfg["model"]["target_param_budget"]),
        float(cfg["model"]["param_tolerance_frac"]),
    )


def test_hybrid_trans_amp_and_gradients() -> None:
    in_ch, num_classes, _, _ = _load_cfg()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HybridTransUNet(in_channels=in_ch, num_classes=num_classes).to(device)
    model.train()

    x = torch.randn(2, in_ch, 256, 256, device=device, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda"):
        out = model(x)
        loss = out.square().mean()

    assert out.shape == (2, num_classes, 256, 256)
    assert torch.isfinite(out).all()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(p.grad).all(), f"NaN/Inf gradient for {name}"

    if not torch.cuda.is_available():
        model.zero_grad(set_to_none=True)
        x_cpu = torch.randn(2, in_ch, 256, 256, dtype=torch.float32, requires_grad=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out_bf16 = model(x_cpu)
            loss_bf16 = out_bf16.float().square().mean()
        assert out_bf16.shape == (2, num_classes, 256, 256)
        assert torch.isfinite(out_bf16).all()
        loss_bf16.backward()
        assert x_cpu.grad is not None and torch.isfinite(x_cpu.grad).all()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"Missing bf16 gradient for {name}"
                assert torch.isfinite(p.grad).all(), f"NaN/Inf bf16 gradient for {name}"

    print("\n[HybridTransUNet AMP] Forward/backward verified with zero NaN gradients.")


def test_iso_parameter_comparison_table() -> None:
    in_ch, num_classes, target_budget, tol = _load_cfg()
    models_list = [
        BaselineUNet(in_channels=in_ch, num_classes=num_classes),
        FourierSegNet(in_channels=in_ch, num_classes=num_classes),
        HybridTransUNet(in_channels=in_ch, num_classes=num_classes),
    ]
    summaries = [get_model_summary(m) for m in models_list]
    anchor_params = int(summaries[0]["trainable_params"])

    min_budget = int(target_budget * (1.0 - tol))
    max_budget = int(target_budget * (1.0 + tol))

    print("\n" + "=" * 86)
    print(f"{'Architecture':<18} | {'Params':>10} | {'Delta Anchor':>13} | {'Depth':>5} | {'Norms':>5} | {'Status'}")
    print("-" * 86)
    for s in summaries:
        p = int(s["trainable_params"])
        delta_pct = ((p - anchor_params) / anchor_params) * 100.0
        ok = (abs(delta_pct) <= 5.0) and (min_budget <= p <= max_budget)
        status = "PASS (+/-5%)" if ok else "FAIL"
        print(
            f"{s['model_name']:<18} | {p:>10,d} | {delta_pct:>+12.2f}% | "
            f"{s['layer_depth']:>5d} | {s['norm_layers']:>5d} | {status}"
        )
        assert min_budget <= p <= max_budget, f"{s['model_name']} outside budget: {p}"
        assert abs(delta_pct) <= 5.0, f"{s['model_name']} exceeds +/-5% parity: {delta_pct:.2f}%"
    print("=" * 86)
