"""Clean baseline training script for 3 iso-parameter architectures x 3 seeds = 9 models."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import HippocampusSliceDataset, load_cached_splits
from src.metrics import compute_clinical_metrics
from src.models import MODEL_NAMES, build_model

SEEDS = (42, 137, 2024)
CHECKPOINT_DIR = Path("results/checkpoints")
SUMMARY_PATH = CHECKPOINT_DIR / "training_summary.json"


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SoftDiceLoss(nn.Module):
    """Multi-class foreground Soft Dice loss over classes 1 and 2."""

    def __init__(self, fg_classes: tuple[int, ...] = (1, 2), eps: float = 1e-6) -> None:
        super().__init__()
        self.fg_classes = fg_classes
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        losses = []
        for cls_id in self.fg_classes:
            p = probs[:, cls_id]
            t = (targets == cls_id).float()
            inter = (p * t).sum()
            denom = p.sum() + t.sum()
            dice = (2.0 * inter + self.eps) / (denom + self.eps)
            losses.append(1.0 - dice)
        return sum(losses) / len(losses)


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader) -> Dict[str, float]:
    model.eval()
    logits_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    for imgs, msks in loader:
        logits = model(imgs)
        logits_all.append(logits.cpu().numpy())
        targets_all.append(msks.cpu().numpy())
    logits_np = np.concatenate(logits_all, axis=0)
    targets_np = np.concatenate(targets_all, axis=0)
    metrics = compute_clinical_metrics(logits_np, targets_np)
    return {
        "macro_dice": metrics["macro_dice"],
        "dice_anterior": metrics["dice_anterior"],
        "dice_posterior": metrics["dice_posterior"],
        "hd95_px": metrics["hd95_px"],
    }


def train_single_run(
    arch: str,
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    force: bool = False,
) -> dict:
    ckpt_path = CHECKPOINT_DIR / f"{arch}_seed{seed}.pt"
    if ckpt_path.exists() and not force:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "history" in ckpt and "best_val_dice" in ckpt:
            print(f"[SKIP] {arch} seed={seed} already trained (best_val_dice={ckpt['best_val_dice']:.4f})")
            return {
                "arch": arch,
                "seed": seed,
                "best_epoch": int(ckpt["best_epoch"]),
                "best_val_dice": float(ckpt["best_val_dice"]),
                "train_time_sec": float(ckpt["train_time_sec"]),
                "epoch1_sec": float(ckpt["history"][0]["epoch_sec"]),
                "checkpoint_path": str(ckpt_path),
                "history": ckpt["history"],
            }

    set_deterministic(seed)
    torch.set_num_threads(4)

    train_ds = HippocampusSliceDataset(X_train, y_train, augment=True, seed=seed)
    val_ds = HippocampusSliceDataset(X_val, y_val, augment=False, seed=seed)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model(arch)
    ce_loss = nn.CrossEntropyLoss()
    dice_loss = SoftDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_dice = -1.0
    best_epoch = 0
    best_state = None
    history = []
    t_run_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for imgs, msks in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = 0.5 * ce_loss(logits, msks) + 0.5 * dice_loss(logits, msks)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        val_metrics = evaluate_loader(model, val_loader)
        ep_sec = time.perf_counter() - t_ep
        train_loss = running_loss / max(1, n_batches)

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_macro_dice": round(val_metrics["macro_dice"], 5),
            "val_dice_ant": round(val_metrics["dice_anterior"], 5),
            "val_dice_post": round(val_metrics["dice_posterior"], 5),
            "val_hd95_px": round(val_metrics["hd95_px"], 3),
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(record)

        if val_metrics["macro_dice"] > best_val_dice:
            best_val_dice = val_metrics["macro_dice"]
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"[{arch} | seed={seed}] Epoch {epoch:02d}/{epochs:02d} "
            f"loss={train_loss:.4f} val_dice={val_metrics['macro_dice']:.4f} "
            f"val_hd95={val_metrics['hd95_px']:.2f}px ({ep_sec:.1f}s)"
        )

    total_sec = time.perf_counter() - t_run_start
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": arch,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_dice": float(best_val_dice),
            "train_time_sec": round(total_sec, 2),
            "model_state_dict": best_state,
            "history": history,
        },
        ckpt_path,
    )

    return {
        "arch": arch,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_dice": float(best_val_dice),
        "train_time_sec": round(total_sec, 2),
        "epoch1_sec": float(history[0]["epoch_sec"]),
        "checkpoint_path": str(ckpt_path),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 9 clean segmentation checkpoints.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--arches", nargs="+", default=list(MODEL_NAMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    splits = load_cached_splits()
    X_train, y_train, _ = splits["train"]
    X_val, y_val, _ = splits["val"]

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    existing: Dict[str, dict] = {}
    if SUMMARY_PATH.exists() and not args.force:
        try:
            data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
            for item in data.get("runs", []):
                existing[f"{item['arch']}_seed{item['seed']}"] = item
        except Exception:
            existing = {}

    runs = []
    for arch in args.arches:
        for seed in args.seeds:
            key = f"{arch}_seed{seed}"
            res = train_single_run(
                arch=arch,
                seed=seed,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                force=args.force,
            )
            existing[key] = res
            runs = [existing[k] for k in sorted(existing)]
            SUMMARY_PATH.write_text(
                json.dumps({"epochs": args.epochs, "runs": runs}, indent=2),
                encoding="utf-8",
            )

    print(f"Completed training summary saved to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
