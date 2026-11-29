"""Patient-level 70/15/15 clinical MRI data pipeline for MSD Task04_Hippocampus."""

from __future__ import annotations

import hashlib
import json
import tarfile
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from data.degradations import ClinicalSensorDegradation

MSD_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar"
RAW_DIR = Path("data/raw")
TAR_PATH = RAW_DIR / "Task04_Hippocampus.tar"
DATASET_DIR = RAW_DIR / "Task04_Hippocampus"
SLICE_INDEX_PATH = Path("data/processed/patient_slice_index_70_15_15.json")
SPLIT_MANIFEST_PATH = Path("artifacts/logs/patient_splits.json")


def ensure_task04_downloaded() -> Path:
    """Ensure MSD Task04_Hippocampus exists locally, downloading via S3/MONAI source if absent."""
    images_tr = DATASET_DIR / "imagesTr"
    labels_tr = DATASET_DIR / "labelsTr"
    if images_tr.exists() and labels_tr.exists():
        return DATASET_DIR

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not TAR_PATH.exists():
        print(f"Downloading {MSD_URL} -> {TAR_PATH} ...")
        urllib.request.urlretrieve(MSD_URL, TAR_PATH)

    with tarfile.open(TAR_PATH, "r") as tf:
        members = [m for m in tf.getmembers() if not Path(m.name).name.startswith("._")]
        top_parts = {Path(m.name).parts[0] for m in members if Path(m.name).parts}
        extract_root = RAW_DIR if "Task04_Hippocampus" in top_parts else DATASET_DIR
        extract_root.mkdir(parents=True, exist_ok=True)
        tf.extractall(path=extract_root, members=members, filter="data")

    assert images_tr.exists() and labels_tr.exists(), (
        f"Expected imagesTr and labelsTr inside {DATASET_DIR}"
    )
    return DATASET_DIR


def _strip_nii_ext(path: Path) -> str:
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return path.stem


def discover_paired_volumes(dataset_dir: Path) -> List[Tuple[str, Path, Path]]:
    """Return sorted (patient_id, image_path, label_path) ignoring macOS resource forks."""
    images_tr = dataset_dir / "imagesTr"
    labels_tr = dataset_dir / "labelsTr"

    img_files = {
        _strip_nii_ext(p): p
        for p in sorted(images_tr.iterdir())
        if p.is_file() and not p.name.startswith("._") and p.name.endswith((".nii.gz", ".nii"))
    }
    lbl_files = {
        _strip_nii_ext(p): p
        for p in sorted(labels_tr.iterdir())
        if p.is_file() and not p.name.startswith("._") and p.name.endswith((".nii.gz", ".nii"))
    }

    if set(img_files.keys()) != set(lbl_files.keys()):
        raise RuntimeError("Mismatch between imagesTr and labelsTr patient IDs.")

    return [(pid, img_files[pid], lbl_files[pid]) for pid in sorted(img_files.keys())]


def _hash_list(items: List[str]) -> str:
    return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()


def split_patients_70_15_15(
    pids: List[str], split_seed: int = 42
) -> Dict[str, List[str]]:
    """Perform strict 70% / 15% / 15% split at the Patient/Subject ID level."""
    sorted_pids = sorted(set(pids))
    n_total = len(sorted_pids)
    n_train = int(round(0.70 * n_total))
    n_val = int(round(0.15 * n_total))
    n_test = n_total - n_train - n_val

    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(n_total)

    train_pids = sorted(sorted_pids[i] for i in perm[:n_train])
    val_pids = sorted(sorted_pids[i] for i in perm[n_train : n_train + n_val])
    test_pids = sorted(sorted_pids[i] for i in perm[n_train + n_val :])

    train_set, val_set, test_set = set(train_pids), set(val_pids), set(test_pids)
    assert train_set.isdisjoint(val_set), "Patient overlap between train and val!"
    assert train_set.isdisjoint(test_set), "Patient overlap between train and test!"
    assert val_set.isdisjoint(test_set), "Patient overlap between val and test!"
    assert len(train_pids) + len(val_pids) + len(test_pids) == n_total

    return {"train": train_pids, "val": val_pids, "test": test_pids}


@lru_cache(maxsize=16)
def _load_canonical_volume_pair(
    img_path_str: str, lbl_path_str: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Load canonical 3D MRI + label volume and apply [0.5, 99.5] pct clipping to [0.0, 1.0]."""
    img_nii = nib.as_closest_canonical(nib.load(img_path_str))
    lbl_nii = nib.as_closest_canonical(nib.load(lbl_path_str))

    img_vol = img_nii.get_fdata(dtype=np.float32)
    lbl_vol = np.asarray(lbl_nii.dataobj, dtype=np.int64)

    lo, hi = np.percentile(img_vol, [0.5, 99.5])
    if hi <= lo:
        img_vol = np.zeros_like(img_vol, dtype=np.float32)
    else:
        img_vol = np.clip(img_vol, lo, hi)
        img_vol = ((img_vol - lo) / (hi - lo)).astype(np.float32)
    return img_vol, lbl_vol


def prepare_patient_splits_and_index(
    split_seed: int = 42,
    min_fg_voxels: int = 10,
    max_slices_per_patient: Optional[int] = None,
    force: bool = False,
) -> Tuple[dict, Dict[str, List[dict]]]:
    """Split patients 70/15/15 BEFORE slice extraction and save artifacts/logs/patient_splits.json."""
    if SLICE_INDEX_PATH.exists() and SPLIT_MANIFEST_PATH.exists() and not force:
        manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
        slice_index = json.loads(SLICE_INDEX_PATH.read_text(encoding="utf-8"))
        if manifest.get("split_seed") == split_seed and manifest.get("min_fg_voxels") == min_fg_voxels:
            return manifest, slice_index

    dataset_dir = ensure_task04_downloaded()
    paired = discover_paired_volumes(dataset_dir)
    pid_to_paths = {pid: (img_p, lbl_p) for pid, img_p, lbl_p in paired}

    # 1. Patient-level 70/15/15 split BEFORE extracting 2D slices
    splits = split_patients_70_15_15(list(pid_to_paths.keys()), split_seed=split_seed)

    # 2. Extract foreground axial slice indices independently per split
    slice_index: Dict[str, List[dict]] = {}
    for split_name, split_pids in splits.items():
        records: List[dict] = []
        for pid in split_pids:
            img_p, lbl_p = pid_to_paths[pid]
            _, lbl_vol = _load_canonical_volume_pair(str(img_p), str(lbl_p))
            fg_counts = (lbl_vol > 0).sum(axis=(0, 1))
            valid_z = np.where(fg_counts >= min_fg_voxels)[0]
            if len(valid_z) == 0:
                valid_z = np.where(fg_counts > 0)[0]
            if max_slices_per_patient is not None and len(valid_z) > max_slices_per_patient:
                chosen = np.linspace(0, len(valid_z) - 1, max_slices_per_patient, dtype=int)
                valid_z = valid_z[chosen]
            for z in valid_z.tolist():
                records.append(
                    {
                        "patient_id": pid,
                        "image_path": str(img_p),
                        "label_path": str(lbl_p),
                        "z_idx": int(z),
                    }
                )
        slice_index[split_name] = records

    # Hard check on extracted slice-level patient sets
    tr_p = {r["patient_id"] for r in slice_index["train"]}
    va_p = {r["patient_id"] for r in slice_index["val"]}
    te_p = {r["patient_id"] for r in slice_index["test"]}
    overlap_tr_va = len(tr_p & va_p)
    overlap_tr_te = len(tr_p & te_p)
    overlap_va_te = len(va_p & te_p)
    assert overlap_tr_va == 0 and overlap_tr_te == 0 and overlap_va_te == 0

    n_total = len(paired)
    manifest = {
        "dataset": "MSD Task04_Hippocampus",
        "source_url": MSD_URL,
        "split_seed": split_seed,
        "min_fg_voxels": min_fg_voxels,
        "target_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "total_patients": n_total,
        "patient_counts": {k: len(v) for k, v in splits.items()},
        "actual_ratios": {k: round(len(v) / n_total, 4) for k, v in splits.items()},
        "slice_counts": {k: len(v) for k, v in slice_index.items()},
        "patient_overlap": {
            "train_val": overlap_tr_va,
            "train_test": overlap_tr_te,
            "val_test": overlap_va_te,
            "total_overlap": overlap_tr_va + overlap_tr_te + overlap_va_te,
        },
        "split_sha256": {k: _hash_list(v) for k, v in splits.items()},
        "patients": splits,
    }

    SPLIT_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    SLICE_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    SLICE_INDEX_PATH.write_text(json.dumps(slice_index), encoding="utf-8")
    return manifest, slice_index


class ClinicalMRIDataset(Dataset):
    """2D axial slice dataset resizing to target image_size and applying deterministic sensor degradations."""

    def __init__(
        self,
        records: List[dict],
        image_size: Tuple[int, int] = (256, 256),
        degradation: Optional[ClinicalSensorDegradation] = None,
    ) -> None:
        self.records = records
        self.image_size = tuple(image_size)
        self.degradation = degradation

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        img_vol, lbl_vol = _load_canonical_volume_pair(rec["image_path"], rec["label_path"])
        z = rec["z_idx"]

        img_2d = torch.from_numpy(img_vol[:, :, z].copy()).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        lbl_2d = torch.from_numpy(lbl_vol[:, :, z].copy()).unsqueeze(0).unsqueeze(0).float()

        img_resized = F.interpolate(
            img_2d, size=self.image_size, mode="bilinear", align_corners=False
        ).squeeze(0)  # (1, H, W)
        lbl_resized = (
            F.interpolate(lbl_2d, size=self.image_size, mode="nearest")
            .squeeze(0)
            .squeeze(0)
            .long()
        )  # (H, W)

        img_resized = torch.clamp(img_resized, 0.0, 1.0).to(torch.float32)
        if self.degradation is not None:
            img_resized = self.degradation(img_resized, sample_idx=idx)

        return img_resized, lbl_resized


def build_dataloaders(
    config_path: str | Path = "configs/experiment_config.yaml",
    degradation: Optional[ClinicalSensorDegradation] = None,
    split_seed: int = 42,
    num_workers: int = 0,
    max_slices_per_patient: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, dict]:
    """Build patient-split train/val/test DataLoaders from experiment_config.yaml."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    image_size = tuple(cfg["data"]["image_size"])
    batch_size = int(cfg["training"]["batch_size"])

    manifest, slice_index = prepare_patient_splits_and_index(
        split_seed=split_seed, max_slices_per_patient=max_slices_per_patient
    )

    train_ds = ClinicalMRIDataset(slice_index["train"], image_size=image_size, degradation=None)
    val_ds = ClinicalMRIDataset(slice_index["val"], image_size=image_size, degradation=None)
    test_ds = ClinicalMRIDataset(
        slice_index["test"], image_size=image_size, degradation=degradation
    )

    gen = torch.Generator().manual_seed(split_seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, generator=gen
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader, manifest


def main() -> None:
    manifest, _ = prepare_patient_splits_and_index(force=True)
    summary = {k: v for k, v in manifest.items() if k != "patients"}
    print(json.dumps(summary, indent=2))
    print(f"Saved patient split assignments to {SPLIT_MANIFEST_PATH}")


if __name__ == "__main__":
    main()
