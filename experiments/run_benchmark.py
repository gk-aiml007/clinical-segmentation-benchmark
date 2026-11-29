"""End-to-end training and 7-condition physics robustness evaluation pipeline."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from monai.losses import DiceCELoss
from torch.utils.data import DataLoader, Dataset

from data.degradations import ClinicalSensorDegradation
from data.loaders import ClinicalMRIDataset, prepare_patient_splits_and_index
from metrics.segmentation import compute_patient_metrics
from models import BaselineUNet, FourierSegNet, HybridTransUNet
from utils.reproducibility import set_deterministic_seed

CHECKPOINTS_DIR = Path("artifacts/checkpoints")
PATIENT_RESULTS_CSV = Path("artifacts/logs/patient_level_results.csv")
SUMMARY_RESULTS_CSV = Path("artifacts/logs/summary_results.csv")

TEST_CONDITIONS: List[Tuple[str, ClinicalSensorDegradation]] = [
    ("clean", ClinicalSensorDegradation(mode="clean", base_seed=42)),
    ("rician_0.05", ClinicalSensorDegradation(mode="rician", sigma=0.05, base_seed=42)),
    ("rician_0.15", ClinicalSensorDegradation(mode="rician", sigma=0.15, base_seed=42)),
    ("rician_0.30", ClinicalSensorDegradation(mode="rician", sigma=0.30, base_seed=42)),
    ("kspace_2x", ClinicalSensorDegradation(mode="kspace", downsample_factor=2, base_seed=42)),
    ("kspace_4x", ClinicalSensorDegradation(mode="kspace", downsample_factor=4, base_seed=42)),
    ("kspace_8x", ClinicalSensorDegradation(mode="kspace", downsample_factor=8, base_seed=42)),
]


def build_model_by_key(model_key: str, in_channels: int, num_classes: int) -> nn.Module:
    if model_key == "unet":
        return BaselineUNet(in_channels=in_channels, num_classes=num_classes)
    if model_key == "fourier":
        return FourierSegNet(in_channels=in_channels, num_classes=num_classes)
    if model_key == "hybrid":
        return HybridTransUNet(in_channels=in_channels, num_classes=num_classes)
    raise ValueError(f"Unknown --model '{model_key}'. Expected one of: unet, fourier, hybrid.")


class OnlineAugmentedMRIDataset(Dataset):
    """Applies random online Rician noise (sigma in [0, 0.20]) and k-space trunc (k in {1,2,4}) with p=0.5."""

    def __init__(self, base_ds: ClinicalMRIDataset, seed: int = 42, p: float = 0.5) -> None:
        self.base_ds = base_ds
        self.p = p
        self.base_seed = seed
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img, mask = self.base_ds[idx]
        if self.rng.random() < self.p:
            sigma = float(self.rng.uniform(0.0, 0.20))
            k = int(self.rng.choice([1, 2, 4]))
            aug_seed = int(self.rng.integers(0, 1_000_000))
            deg = ClinicalSensorDegradation(
                mode="combined", sigma=sigma, downsample_factor=k, base_seed=aug_seed
            )
            img = deg(img, sample_idx=idx)
        return img, mask


def _select_test_records(
    records: List[dict], max_slices_per_patient: Optional[int]
) -> List[dict]:
    if max_slices_per_patient is None:
        return records
    by_pid: Dict[str, List[dict]] = {}
    for rec in records:
        by_pid.setdefault(rec["patient_id"], []).append(rec)
    selected: List[dict] = []
    for pid in sorted(by_pid.keys()):
        recs = by_pid[pid]
        if len(recs) <= max_slices_per_patient:
            selected.extend(recs)
        elif max_slices_per_patient == 1:
            selected.append(recs[len(recs) // 2])
        else:
            idxs = np.linspace(0, len(recs) - 1, max_slices_per_patient, dtype=int)
            for i in idxs.tolist():
                selected.append(recs[i])
    return selected


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    records: List[dict],
    image_size: Tuple[int, int],
    batch_size: int,
    num_classes: int,
    device: torch.device,
    degradation: Optional[ClinicalSensorDegradation] = None,
    max_batches: Optional[int] = None,
) -> Dict[str, object]:
    model.eval()
    ds = ClinicalMRIDataset(records, image_size=image_size, degradation=degradation)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    preds_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    pids_all: List[str] = []
    seen = 0

    for b_idx, (imgs, masks) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        imgs = imgs.to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(imgs)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        preds_all.append(preds)
        targets_all.append(masks.numpy())

        batch_len = len(preds)
        pids_all.extend(r["patient_id"] for r in records[seen : seen + batch_len])
        seen += batch_len

    preds_np = np.concatenate(preds_all, axis=0)
    targets_np = np.concatenate(targets_all, axis=0)
    return compute_patient_metrics(preds_np, targets_np, pids_all, num_classes=num_classes)


def _upsert_csv(path: Path, new_df: pd.DataFrame, key_cols: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old_df = pd.read_csv(path)
        key_df = new_df[key_cols].drop_duplicates()
        merged = old_df.merge(key_df, on=key_cols, how="left", indicator=True)
        keep_old = old_df[merged["_merge"].values == "left_only"]
        combined = pd.concat([keep_old, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate segmentation benchmark.")
    parser.add_argument("--model", choices=["unet", "fourier", "hybrid"], required=True)
    parser.add_argument("--train_mode", choices=["clean", "augmented"], default="clean")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--config", type=str, default="configs/experiment_config.yaml")
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_val_batches", type=int, default=None)
    parser.add_argument("--max_test_slices_per_patient", type=int, default=None)
    args = parser.parse_args()

    set_deterministic_seed(args.seed)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    image_size = tuple(int(v) for v in cfg["data"]["image_size"])
    in_channels = int(cfg["data"]["in_channels"])
    num_classes = int(cfg["data"]["num_classes"])
    batch_size = int(cfg["training"]["batch_size"])
    lr = float(cfg["training"]["lr"])
    weight_decay = float(cfg["training"]["weight_decay"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda_amp = device.type == "cuda"

    _, slice_index = prepare_patient_splits_and_index(split_seed=42)
    train_base = ClinicalMRIDataset(slice_index["train"], image_size=image_size, degradation=None)
    train_ds: Dataset = (
        OnlineAugmentedMRIDataset(train_base, seed=args.seed, p=0.5)
        if args.train_mode == "augmented"
        else train_base
    )
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=gen
    )

    model = build_model_by_key(args.model, in_channels=in_channels, num_classes=num_classes).to(
        device
    )
    criterion = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if args.epochs <= 1:
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.ConstantLR(
            optimizer, factor=1.0, total_iters=1
        )
    else:
        warmup_epochs = min(5, args.epochs - 1)
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0 / max(1, warmup_epochs),
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs - warmup_epochs)
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
        )

    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp)

    best_val_dsc = -1.0
    best_epoch = 0
    ckpt_path = CHECKPOINTS_DIR / f"{args.model}_{args.train_mode}_seed{args.seed}_best.pt"
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    t_train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for b_idx, (imgs, masks) in enumerate(train_loader):
            if args.max_train_batches is not None and b_idx >= args.max_train_batches:
                break
            imgs = imgs.to(device)
            masks = masks.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda_amp):
                logits = model(imgs)
                loss = criterion(logits, masks.unsqueeze(1))

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        val_res = evaluate_dataset(
            model=model,
            records=slice_index["val"],
            image_size=image_size,
            batch_size=batch_size,
            num_classes=num_classes,
            device=device,
            degradation=None,
            max_batches=args.max_val_batches,
        )
        val_dsc = float(val_res["dsc_mean"])
        ep_sec = time.perf_counter() - t_ep

        if val_dsc > best_val_dsc:
            best_val_dsc = val_dsc
            best_epoch = epoch
            torch.save(
                {
                    "model": args.model,
                    "train_mode": args.train_mode,
                    "seed": args.seed,
                    "best_epoch": best_epoch,
                    "best_val_dsc": best_val_dsc,
                    "epochs": args.epochs,
                    "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                },
                ckpt_path,
            )

        print(
            f"[{args.model} | {args.train_mode} | seed={args.seed}] "
            f"Epoch {epoch:02d}/{args.epochs:02d} loss={running_loss / max(1, n_batches):.4f} "
            f"val_dsc={val_dsc:.4f} val_hd95={float(val_res['hd95_mean']):.2f}px "
            f"lr={optimizer.param_groups[0]['lr']:.2e} ({ep_sec:.1f}s)",
            flush=True,
        )

    train_time_sec = round(time.perf_counter() - t_train_start, 2)

    # Reload best validation checkpoint and evaluate across all 7 test conditions
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_records = _select_test_records(slice_index["test"], args.max_test_slices_per_patient)
    patient_rows: List[dict] = []
    summary_rows: List[dict] = []

    for cond_name, deg in TEST_CONDITIONS:
        res = evaluate_dataset(
            model=model,
            records=test_records,
            image_size=image_size,
            batch_size=batch_size,
            num_classes=num_classes,
            device=device,
            degradation=deg,
            max_batches=None,
        )
        per_patient: Dict[str, Dict[str, float]] = res["per_patient"]  # type: ignore[assignment]
        for pid, metrics_dict in sorted(per_patient.items()):
            patient_rows.append(
                {
                    "model": args.model,
                    "train_mode": args.train_mode,
                    "seed": args.seed,
                    "test_condition": cond_name,
                    "patient_id": pid,
                    "dice": metrics_dict["dsc"],
                    "iou": metrics_dict["iou"],
                    "hd95": metrics_dict["hd95"],
                    "nsd": metrics_dict["nsd"],
                }
            )

        summary_rows.append(
            {
                "model": args.model,
                "train_mode": args.train_mode,
                "seed": args.seed,
                "test_condition": cond_name,
                "n_patients": int(res["n_patients"]),
                "n_slices": int(res["n_slices"]),
                "dice_mean": float(res["dsc_mean"]),
                "dice_std": float(res["dsc_std"]),
                "iou_mean": float(res["iou_mean"]),
                "iou_std": float(res["iou_std"]),
                "hd95_mean": float(res["hd95_mean"]),
                "hd95_std": float(res["hd95_std"]),
                "nsd_mean": float(res["nsd_mean"]),
                "nsd_std": float(res["nsd_std"]),
                "best_epoch": int(best_epoch),
                "best_val_dsc": float(best_val_dsc),
                "epochs": int(args.epochs),
                "train_time_sec": float(train_time_sec),
            }
        )
        print(
            f"  [Eval {args.model} | {cond_name:<12}] "
            f"DSC={float(res['dsc_mean']):.4f} IoU={float(res['iou_mean']):.4f} "
            f"HD95={float(res['hd95_mean']):.2f}px NSD={float(res['nsd_mean']):.4f}",
            flush=True,
        )

    df_patient = pd.DataFrame(patient_rows)
    df_summary = pd.DataFrame(summary_rows)
    assert not df_patient.isna().any().any(), "NaN values detected in patient_level_results!"
    assert not df_summary.isna().any().any(), "NaN values detected in summary_results!"

    _upsert_csv(
        PATIENT_RESULTS_CSV,
        df_patient,
        key_cols=["model", "train_mode", "seed", "test_condition", "patient_id"],
    )
    _upsert_csv(
        SUMMARY_RESULTS_CSV,
        df_summary,
        key_cols=["model", "train_mode", "seed", "test_condition"],
    )
    print(f"Saved checkpoint -> {ckpt_path}")
    print(f"Updated {PATIENT_RESULTS_CSV} and {SUMMARY_RESULTS_CSV}")


if __name__ == "__main__":
    main()
