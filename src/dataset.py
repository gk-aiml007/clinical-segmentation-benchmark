"""Dataset download, preprocessing, and zero-overlap patient split verification for MSD Task04_Hippocampus."""

from __future__ import annotations

import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

MSD_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar"
RAW_DIR = Path("data/raw")
TAR_PATH = RAW_DIR / "Task04_Hippocampus.tar"
DATASET_DIR = RAW_DIR / "Task04_Hippocampus"
PROCESSED_DIR = Path("data/processed")
CACHE_PATH = PROCESSED_DIR / "slices_cache.npz"
SPLITS_PATH = PROCESSED_DIR / "splits.json"
SPLIT_AUDIT_PATH = Path("results/split_audit.json")

SPLIT_SEED = 42
N_TRAIN_PATIENTS = 170
N_VAL_PATIENTS = 35
N_TEST_PATIENTS = 55
TARGET_SIZE = (64, 64)
MIN_FG_VOXELS = 20
MAX_SLICES_PER_PATIENT = 6


def download_and_extract() -> Path:
    """Download MSD Task04_Hippocampus archive if missing and extract cleanly."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not TAR_PATH.exists():
        print(f"Downloading {MSD_URL} -> {TAR_PATH} ...")
        urllib.request.urlretrieve(MSD_URL, TAR_PATH)
        print(f"Downloaded {TAR_PATH.stat().st_size / (1024 ** 2):.2f} MB")

    images_tr = DATASET_DIR / "imagesTr"
    labels_tr = DATASET_DIR / "labelsTr"
    if not (images_tr.exists() and labels_tr.exists()):
        print(f"Extracting {TAR_PATH} -> {RAW_DIR} ...")
        with tarfile.open(TAR_PATH, "r") as tf:
            members = [
                m
                for m in tf.getmembers()
                if not Path(m.name).name.startswith("._")
            ]
            top_parts = {Path(m.name).parts[0] for m in members if Path(m.name).parts}
            extract_root = RAW_DIR if "Task04_Hippocampus" in top_parts else DATASET_DIR
            extract_root.mkdir(parents=True, exist_ok=True)
            tf.extractall(path=extract_root, members=members)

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
    """Return sorted list of (patient_id, image_path, label_path) ignoring resource forks."""
    images_tr = dataset_dir / "imagesTr"
    labels_tr = dataset_dir / "labelsTr"

    img_files = {
        _strip_nii_ext(p): p
        for p in sorted(images_tr.iterdir())
        if p.is_file()
        and not p.name.startswith("._")
        and p.name.endswith((".nii.gz", ".nii"))
    }
    lbl_files = {
        _strip_nii_ext(p): p
        for p in sorted(labels_tr.iterdir())
        if p.is_file()
        and not p.name.startswith("._")
        and p.name.endswith((".nii.gz", ".nii"))
    }

    assert set(img_files.keys()) == set(lbl_files.keys()), (
        "Mismatch between imagesTr and labelsTr patient IDs"
    )
    pids = sorted(img_files.keys())
    return [(pid, img_files[pid], lbl_files[pid]) for pid in pids]


def _hash_list(items: List[str]) -> str:
    payload = "\n".join(items).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def create_patient_splits(
    pids: List[str],
    seed: int = SPLIT_SEED,
    n_train: int = N_TRAIN_PATIENTS,
    n_val: int = N_VAL_PATIENTS,
    n_test: int = N_TEST_PATIENTS,
) -> Dict[str, List[str]]:
    """Create deterministic patient-level train/val/test splits with hard 0-overlap checks."""
    sorted_pids = sorted(pids)
    assert len(sorted_pids) == n_train + n_val + n_test, (
        f"Expected {n_train + n_val + n_test} patients, found {len(sorted_pids)}"
    )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sorted_pids))

    train_pids = sorted(sorted_pids[i] for i in perm[:n_train])
    val_pids = sorted(sorted_pids[i] for i in perm[n_train : n_train + n_val])
    test_pids = sorted(sorted_pids[i] for i in perm[n_train + n_val :])

    train_set, val_set, test_set = set(train_pids), set(val_pids), set(test_pids)
    assert train_set.isdisjoint(val_set), "Patient overlap detected between train and val!"
    assert train_set.isdisjoint(test_set), "Patient overlap detected between train and test!"
    assert val_set.isdisjoint(test_set), "Patient overlap detected between val and test!"
    assert len(train_set | val_set | test_set) == len(sorted_pids)

    return {"train": train_pids, "val": val_pids, "test": test_pids}


def extract_patient_slices(
    img_path: Path,
    lbl_path: Path,
    target_size: Tuple[int, int] = TARGET_SIZE,
    min_fg_voxels: int = MIN_FG_VOXELS,
    max_slices: int = MAX_SLICES_PER_PATIENT,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a 3D MRI + mask, normalize volume, select foreground axial slices, resize to 64x64."""
    img_nii = nib.as_closest_canonical(nib.load(str(img_path)))
    lbl_nii = nib.as_closest_canonical(nib.load(str(lbl_path)))

    img_vol = img_nii.get_fdata(dtype=np.float32)
    lbl_vol = np.asarray(lbl_nii.dataobj, dtype=np.int64)

    lo, hi = np.percentile(img_vol, [0.5, 99.5])
    if hi <= lo:
        img_vol = np.zeros_like(img_vol, dtype=np.float32)
    else:
        img_vol = np.clip(img_vol, lo, hi)
        img_vol = ((img_vol - lo) / (hi - lo)).astype(np.float32)

    fg_counts = (lbl_vol > 0).sum(axis=(0, 1))
    valid_z = np.where(fg_counts >= min_fg_voxels)[0]
    if len(valid_z) == 0:
        valid_z = np.where(fg_counts > 0)[0]
    assert len(valid_z) > 0, f"No foreground slices found in {lbl_path}"

    if len(valid_z) > max_slices:
        chosen_idx = np.linspace(0, len(valid_z) - 1, max_slices, dtype=int)
        selected_z = valid_z[chosen_idx]
    else:
        selected_z = valid_z

    imgs_2d = torch.from_numpy(img_vol[:, :, selected_z].transpose(2, 0, 1)).unsqueeze(1)
    lbls_2d = (
        torch.from_numpy(lbl_vol[:, :, selected_z].transpose(2, 0, 1))
        .unsqueeze(1)
        .float()
    )

    imgs_resized = F.interpolate(
        imgs_2d, size=target_size, mode="bilinear", align_corners=False
    )
    lbls_resized = F.interpolate(lbls_2d, size=target_size, mode="nearest")

    X = np.clip(imgs_resized.squeeze(1).numpy(), 0.0, 1.0).astype(np.float32)
    y = lbls_resized.squeeze(1).numpy().astype(np.int64)
    return X, y


def build_and_save_dataset(force: bool = False) -> dict:
    """Download, split, preprocess, verify 0-overlap, and cache dataset."""
    dataset_dir = download_and_extract()
    paired = discover_paired_volumes(dataset_dir)
    all_pids = [pid for pid, _, _ in paired]
    pid_to_paths = {pid: (img_p, lbl_p) for pid, img_p, lbl_p in paired}

    splits = create_patient_splits(all_pids)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if CACHE_PATH.exists() and not force:
        data = np.load(CACHE_PATH, allow_pickle=False)
        slice_counts = {
            "train": int(len(data["X_train"])),
            "val": int(len(data["X_val"])),
            "test": int(len(data["X_test"])),
        }
    else:
        arrays: Dict[str, np.ndarray] = {}
        slice_counts = {}
        for split_name, split_pids in splits.items():
            x_list, y_list, p_list = [], [], []
            for pid in split_pids:
                img_p, lbl_p = pid_to_paths[pid]
                X_p, y_p = extract_patient_slices(img_p, lbl_p)
                x_list.append(X_p)
                y_list.append(y_p)
                p_list.extend([pid] * len(X_p))
            arrays[f"X_{split_name}"] = np.concatenate(x_list, axis=0).astype(np.float32)
            arrays[f"y_{split_name}"] = np.concatenate(y_list, axis=0).astype(np.int64)
            arrays[f"pid_{split_name}"] = np.array(p_list)
            slice_counts[split_name] = int(len(arrays[f"X_{split_name}"]))

        np.savez_compressed(CACHE_PATH, **arrays)

    # Verify cached slices also have 0 patient overlap
    cached = np.load(CACHE_PATH, allow_pickle=False)
    tr_p = set(cached["pid_train"].tolist())
    va_p = set(cached["pid_val"].tolist())
    te_p = set(cached["pid_test"].tolist())

    overlap_tr_va = len(tr_p & va_p)
    overlap_tr_te = len(tr_p & te_p)
    overlap_va_te = len(va_p & te_p)
    assert overlap_tr_va == 0 and overlap_tr_te == 0 and overlap_va_te == 0

    SPLITS_PATH.write_text(json.dumps(splits, indent=2), encoding="utf-8")

    audit = {
        "dataset": "MSD Task04_Hippocampus",
        "source_url": MSD_URL,
        "split_seed": SPLIT_SEED,
        "target_slice_size": list(TARGET_SIZE),
        "classes": {"0": "background", "1": "anterior_hippocampus", "2": "posterior_hippocampus"},
        "total_patients": len(all_pids),
        "patient_counts": {k: len(v) for k, v in splits.items()},
        "slice_counts": slice_counts,
        "patient_overlap": {
            "train_val": overlap_tr_va,
            "train_test": overlap_tr_te,
            "val_test": overlap_va_te,
            "total_overlap": overlap_tr_va + overlap_tr_te + overlap_va_te,
        },
        "split_sha256": {k: _hash_list(v) for k, v in splits.items()},
        "cache_path": str(CACHE_PATH),
    }
    SPLIT_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def load_cached_splits() -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load cached train/val/test arrays from slices_cache.npz."""
    if not CACHE_PATH.exists():
        build_and_save_dataset()
    data = np.load(CACHE_PATH, allow_pickle=False)
    return {
        "train": (data["X_train"], data["y_train"], data["pid_train"]),
        "val": (data["X_val"], data["y_val"], data["pid_val"]),
        "test": (data["X_test"], data["y_test"], data["pid_test"]),
    }


class HippocampusSliceDataset(Dataset):
    """PyTorch dataset of 2D 64x64 hippocampus MRI slices with optional spatial augmentation."""

    def __init__(
        self,
        images: np.ndarray,
        masks: np.ndarray,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.images = np.asarray(images, dtype=np.float32)
        self.masks = np.asarray(masks, dtype=np.int64)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx].copy()
        msk = self.masks[idx].copy()

        if self.augment:
            if self.rng.random() < 0.5:
                img = np.flip(img, axis=1).copy()
                msk = np.flip(msk, axis=1).copy()
            if self.rng.random() < 0.5:
                img = np.flip(img, axis=0).copy()
                msk = np.flip(msk, axis=0).copy()
            dy = int(self.rng.integers(-3, 4))
            dx = int(self.rng.integers(-3, 4))
            if dy != 0 or dx != 0:
                img_pad = np.pad(img, ((3, 3), (3, 3)), mode="constant", constant_values=0.0)
                msk_pad = np.pad(msk, ((3, 3), (3, 3)), mode="constant", constant_values=0)
                h, w = img.shape
                img = img_pad[3 - dy : 3 - dy + h, 3 - dx : 3 - dx + w]
                msk = msk_pad[3 - dy : 3 - dy + h, 3 - dx : 3 - dx + w]

        img_t = torch.from_numpy(img).unsqueeze(0)  # (1, H, W)
        msk_t = torch.from_numpy(msk).long()  # (H, W)
        return img_t, msk_t


def main() -> None:
    audit = build_and_save_dataset()
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
