"""Clinical segmentation metrics with deterministic empty-mask contracts."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def _extract_surface(mask: np.ndarray) -> np.ndarray:
    """Extract 1-pixel boundary of a 2D boolean foreground mask."""
    eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return mask ^ eroded


def compute_binary_metrics(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    nsd_tolerance: float = 2.0,
) -> Dict[str, float]:
    """Compute DSC, IoU, HD95 (px), and NSD (tau=nsd_tolerance px) for a 2D binary mask pair."""
    pred = np.asarray(pred_bin, dtype=bool)
    gt = np.asarray(gt_bin, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}.")

    h, w = gt.shape[-2], gt.shape[-1]
    pred_any = bool(pred.any())
    gt_any = bool(gt.any())

    # Clinical edge-case contract
    if not gt_any and not pred_any:
        return {"dsc": 1.0, "iou": 1.0, "hd95": 0.0, "nsd": 1.0}
    if gt_any != pred_any:
        return {
            "dsc": 0.0,
            "iou": 0.0,
            "hd95": float(math.hypot(float(h), float(w))),
            "nsd": 0.0,
        }

    inter = float(np.logical_and(pred, gt).sum())
    p_sum = float(pred.sum())
    g_sum = float(gt.sum())
    dsc = (2.0 * inter) / (p_sum + g_sum)
    iou = inter / (p_sum + g_sum - inter)

    pred_surf = _extract_surface(pred)
    gt_surf = _extract_surface(gt)

    dt_gt = distance_transform_edt(~gt_surf)
    dt_pred = distance_transform_edt(~pred_surf)

    d_p2g = dt_gt[pred_surf]
    d_g2p = dt_pred[gt_surf]
    all_d = np.concatenate([d_p2g, d_g2p])

    hd95 = float(np.percentile(all_d, 95))
    nsd = float(
        ((d_p2g <= nsd_tolerance).sum() + (d_g2p <= nsd_tolerance).sum())
        / (len(d_p2g) + len(d_g2p))
    )
    return {"dsc": float(dsc), "iou": float(iou), "hd95": hd95, "nsd": nsd}


def compute_slice_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    num_classes: int = 3,
    nsd_tolerance: float = 2.0,
) -> Dict[str, float]:
    """Compute foreground-averaged DSC, IoU, HD95, and NSD across classes 1..num_classes-1."""
    dscs, ious, hd95s, nsds = [], [], [], []
    per_class: Dict[str, float] = {}
    for cls_id in range(1, num_classes):
        m = compute_binary_metrics(
            pred_mask == cls_id, gt_mask == cls_id, nsd_tolerance=nsd_tolerance
        )
        dscs.append(m["dsc"])
        ious.append(m["iou"])
        hd95s.append(m["hd95"])
        nsds.append(m["nsd"])
        per_class[f"dsc_c{cls_id}"] = m["dsc"]
        per_class[f"hd95_c{cls_id}"] = m["hd95"]

    return {
        "dsc": float(np.mean(dscs)),
        "iou": float(np.mean(ious)),
        "hd95": float(np.mean(hd95s)),
        "nsd": float(np.mean(nsds)),
        **per_class,
    }


def compute_patient_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    patient_ids: Sequence[str],
    num_classes: int = 3,
    nsd_tolerance: float = 2.0,
) -> Dict[str, object]:
    """Aggregate foreground-averaged DSC, IoU, HD95, and NSD per patient and across cohort."""
    if not (len(preds) == len(targets) == len(patient_ids)):
        raise ValueError("preds, targets, and patient_ids must have equal length.")

    grouped: Dict[str, List[Dict[str, float]]] = {}
    for pred_i, gt_i, pid in zip(preds, targets, patient_ids):
        m = compute_slice_metrics(
            pred_i, gt_i, num_classes=num_classes, nsd_tolerance=nsd_tolerance
        )
        grouped.setdefault(str(pid), []).append(m)

    per_patient: Dict[str, Dict[str, float]] = {}
    for pid, slice_list in sorted(grouped.items()):
        per_patient[pid] = {
            k: float(np.mean([s[k] for s in slice_list]))
            for k in ("dsc", "iou", "hd95", "nsd")
        }

    cohort = {}
    for metric in ("dsc", "iou", "hd95", "nsd"):
        vals = [per_patient[pid][metric] for pid in per_patient]
        cohort[f"{metric}_mean"] = float(np.mean(vals))
        cohort[f"{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    return {
        "n_patients": len(per_patient),
        "n_slices": len(preds),
        **cohort,
        "per_patient": per_patient,
    }
