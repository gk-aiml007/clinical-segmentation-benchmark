"""Biostatistical analysis: seed aggregation, bootstrap 95% CIs, paired Wilcoxon & Holm-Bonferroni."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = ("dice", "iou", "hd95", "nsd")
MODELS = ("unet", "fourier", "hybrid")
MODEL_LABELS = {
    "unet": "BaselineUNet",
    "fourier": "FourierSegNet",
    "hybrid": "HybridTransUNet",
}
TRAIN_MODES = ("clean", "augmented")
CONDITIONS = (
    "clean",
    "rician_0.05",
    "rician_0.15",
    "rician_0.30",
    "kspace_2x",
    "kspace_4x",
    "kspace_8x",
)


def bootstrap_ci_mean(
    values: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> Tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval for the sample mean."""
    rng = np.random.default_rng(seed)
    n = len(values)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = values[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def compute_cohort_statistics(
    df_pat: pd.DataFrame, n_boot: int = 1000, seed: int = 42
) -> pd.DataFrame:
    """Average per-patient scores across seeds, then compute Mean+-Std, Median (IQR), and 95% CI."""
    pat_agg = (
        df_pat.groupby(["model", "train_mode", "test_condition", "patient_id"], as_index=False)[
            list(METRICS)
        ]
        .mean()
    )

    rows = []
    for train_mode in TRAIN_MODES:
        for cond in CONDITIONS:
            for model in MODELS:
                sub = pat_agg[
                    (pat_agg["model"] == model)
                    & (pat_agg["train_mode"] == train_mode)
                    & (pat_agg["test_condition"] == cond)
                ]
                if sub.empty:
                    continue
                rec: Dict[str, object] = {
                    "model": model,
                    "architecture": MODEL_LABELS[model],
                    "train_mode": train_mode,
                    "test_condition": cond,
                    "n_patients": int(len(sub)),
                }
                for m_idx, metric in enumerate(METRICS):
                    vals = sub[metric].to_numpy(dtype=np.float64)
                    q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
                    ci_lo, ci_hi = bootstrap_ci_mean(vals, n_boot=n_boot, seed=seed + m_idx)
                    rec[f"{metric}_mean"] = round(float(np.mean(vals)), 5)
                    rec[f"{metric}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 5)
                    rec[f"{metric}_median"] = round(float(q50), 5)
                    rec[f"{metric}_iqr"] = round(float(q75 - q25), 5)
                    rec[f"{metric}_ci95_lo"] = round(ci_lo, 5)
                    rec[f"{metric}_ci95_hi"] = round(ci_hi, 5)
                rows.append(rec)

    return pd.DataFrame(rows)


def compute_paired_wilcoxon(
    df_pat: pd.DataFrame, n_boot: int = 1000, seed: int = 42
) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank tests vs BaselineUNet with Holm-Bonferroni correction."""
    pat_agg = (
        df_pat.groupby(["model", "train_mode", "test_condition", "patient_id"], as_index=False)[
            list(METRICS)
        ]
        .mean()
    )

    rows = []
    for train_mode in TRAIN_MODES:
        for metric in ("dice", "hd95"):
            raw_p_list: List[float] = []
            family_rows: List[dict] = []

            for cond in CONDITIONS:
                base_sub = pat_agg[
                    (pat_agg["model"] == "unet")
                    & (pat_agg["train_mode"] == train_mode)
                    & (pat_agg["test_condition"] == cond)
                ].set_index("patient_id")
                if base_sub.empty:
                    continue

                for comp_model in ("fourier", "hybrid"):
                    comp_sub = pat_agg[
                        (pat_agg["model"] == comp_model)
                        & (pat_agg["train_mode"] == train_mode)
                        & (pat_agg["test_condition"] == cond)
                    ].set_index("patient_id")
                    if comp_sub.empty:
                        continue

                    common_pids = sorted(set(base_sub.index) & set(comp_sub.index))
                    v_base = base_sub.loc[common_pids, metric].to_numpy(dtype=np.float64)
                    v_comp = comp_sub.loc[common_pids, metric].to_numpy(dtype=np.float64)
                    diff = v_comp - v_base

                    if np.allclose(diff, 0.0, atol=1e-12):
                        w_stat, p_raw = 0.0, 1.0
                    else:
                        res = wilcoxon(v_comp, v_base, zero_method="wilcox", alternative="two-sided")
                        w_stat, p_raw = float(res.statistic), float(res.pvalue)

                    ci_lo, ci_hi = bootstrap_ci_mean(diff, n_boot=n_boot, seed=seed)
                    raw_p_list.append(p_raw)
                    family_rows.append(
                        {
                            "train_mode": train_mode,
                            "test_condition": cond,
                            "metric": metric,
                            "comparator": MODEL_LABELS[comp_model],
                            "reference": MODEL_LABELS["unet"],
                            "n_patients": int(len(common_pids)),
                            "ref_mean": round(float(np.mean(v_base)), 5),
                            "comp_mean": round(float(np.mean(v_comp)), 5),
                            "mean_diff": round(float(np.mean(diff)), 5),
                            "diff_ci95_lo": round(ci_lo, 5),
                            "diff_ci95_hi": round(ci_hi, 5),
                            "wilcoxon_stat": round(w_stat, 2),
                            "p_raw": p_raw,
                        }
                    )

            adj_p = holm_bonferroni(raw_p_list)
            for rec, p_adj in zip(family_rows, adj_p):
                rec["p_holm"] = p_adj
                rec["significant_0_05"] = bool(p_adj < 0.05)
                rows.append(rec)

    return pd.DataFrame(rows)


def _format_summary_for_paper(df_sum: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "Train Mode": df_sum["train_mode"],
            "Condition": df_sum["test_condition"],
            "Architecture": df_sum["architecture"],
            "DSC Mean +/- Std": df_sum.apply(
                lambda r: f"{r['dice_mean']:.4f} +/- {r['dice_std']:.4f}", axis=1
            ),
            "DSC Median (IQR)": df_sum.apply(
                lambda r: f"{r['dice_median']:.4f} ({r['dice_iqr']:.4f})", axis=1
            ),
            "DSC 95% CI": df_sum.apply(
                lambda r: f"[{r['dice_ci95_lo']:.4f}, {r['dice_ci95_hi']:.4f}]", axis=1
            ),
            "HD95 Mean +/- Std": df_sum.apply(
                lambda r: f"{r['hd95_mean']:.2f} +/- {r['hd95_std']:.2f}", axis=1
            ),
            "NSD Mean +/- Std": df_sum.apply(
                lambda r: f"{r['nsd_mean']:.4f} +/- {r['nsd_std']:.4f}", axis=1
            ),
        }
    )
    return out


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in df.columns) + " |")
    return "\n".join(lines) + "\n"


def _df_to_latex_table(df: pd.DataFrame, caption: str, label: str) -> str:
    col_fmt = "l" * len(df.columns)
    escaped_cols = [str(c).replace("_", "\\_").replace("%", "\\%") for c in df.columns]
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_fmt}}}",
        "\\hline",
        " & ".join(escaped_cols) + " \\\\",
        "\\hline",
    ]
    for _, row in df.iterrows():
        vals = [
            str(row[c]).replace("_", "\\_").replace("%", "\\%")
            for c in df.columns
        ]
        lines.append(" & ".join(vals) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines) + "\n"


def run_analysis(
    patient_csv: Path,
    summary_csv: Path,
    out_dir: Path,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not patient_csv.exists():
        raise FileNotFoundError(
            f"Missing {patient_csv}. Execute `python experiments/run_all.py` first to generate patient-level results."
        )
    if not summary_csv.exists():
        raise FileNotFoundError(
            f"Missing {summary_csv}. Execute `python experiments/run_all.py` first to generate summary results."
        )

    df_pat = pd.read_csv(patient_csv)
    _ = pd.read_csv(summary_csv)

    df_stats = compute_cohort_statistics(df_pat, n_boot=n_boot, seed=seed)
    df_wilcoxon = compute_paired_wilcoxon(df_pat, n_boot=n_boot, seed=seed)

    assert not df_stats.isna().any().any(), "NaNs detected in statistical summary!"
    assert not df_wilcoxon.isna().any().any(), "NaNs detected in Wilcoxon results!"

    out_dir.mkdir(parents=True, exist_ok=True)
    df_stats.to_csv(out_dir / "statistical_summary.csv", index=False)
    df_wilcoxon.to_csv(out_dir / "wilcoxon_tests.csv", index=False)

    paper_summary = _format_summary_for_paper(df_stats)
    (out_dir / "statistical_summary.md").write_text(
        _df_to_markdown_table(paper_summary), encoding="utf-8"
    )
    (out_dir / "statistical_summary.tex").write_text(
        _df_to_latex_table(
            paper_summary,
            caption="Cohort segmentation performance across physics degradation tiers (Mean +/- Std, Median (IQR), 95\\% Bootstrap CI).",
            label="tab:cohort_summary",
        ),
        encoding="utf-8",
    )

    wilcoxon_fmt = df_wilcoxon.copy()
    wilcoxon_fmt["p_raw"] = wilcoxon_fmt["p_raw"].map(lambda x: f"{x:.3e}")
    wilcoxon_fmt["p_holm"] = wilcoxon_fmt["p_holm"].map(lambda x: f"{x:.3e}")
    (out_dir / "wilcoxon_tests.md").write_text(
        _df_to_markdown_table(wilcoxon_fmt), encoding="utf-8"
    )
    (out_dir / "wilcoxon_tests.tex").write_text(
        _df_to_latex_table(
            wilcoxon_fmt,
            caption="Paired Wilcoxon signed-rank tests vs. BaselineUNet with Holm-Bonferroni correction.",
            label="tab:wilcoxon_tests",
        ),
        encoding="utf-8",
    )

    print("\n=== Cohort Biostatistics Summary ===")
    print(paper_summary.to_string(index=False))
    print("\n=== Paired Wilcoxon Signed-Rank Tests (Holm-Bonferroni Corrected) ===")
    print(wilcoxon_fmt.to_string(index=False))
    print(f"\nExported CSV, Markdown, and LaTeX tables to {out_dir}")
    return df_stats, df_wilcoxon


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute cohort biostatistics and hypothesis tests.")
    parser.add_argument("--patient_csv", type=Path, default=Path("artifacts/logs/patient_level_results.csv"))
    parser.add_argument("--summary_csv", type=Path, default=Path("artifacts/logs/summary_results.csv"))
    parser.add_argument("--out_dir", type=Path, default=Path("artifacts/tables"))
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_analysis(
        patient_csv=args.patient_csv,
        summary_csv=args.summary_csv,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
