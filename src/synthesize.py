"""Statistical significance testing, multi-objective Pareto synthesis, and figure generation."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from src.models import MODEL_NAMES
from src.physics_degradation import CONDITIONS

MATRIX_PATH = Path("results/matrix_126.csv")
PATIENT_SCORES_PATH = Path("results/patient_scores_126.csv")
SUMMARY_PATH = Path("results/summary_by_arch.csv")
STATS_REPORT_PATH = Path("results/stats_report.json")
FIGURES_DIR = Path("results/figures")


def holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def bootstrap_ci_mean_diff(
    diff: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def compute_paired_stats(df_pat: pd.DataFrame) -> Dict[str, dict]:
    """Run Friedman omnibus + pairwise Wilcoxon + Holm-Bonferroni + Cohen's d + 95% bootstrap CI."""
    scopes = {
        "clean": df_pat[df_pat["condition"] == "clean"],
        "mean_degraded": df_pat[df_pat["condition"] != "clean"],
        "rician_noise": df_pat[df_pat["family"] == "rician_noise"],
        "kspace_motion": df_pat[df_pat["family"] == "kspace_motion"],
        "bias_field": df_pat[df_pat["family"] == "bias_field"],
        "kspace_undersamp": df_pat[df_pat["family"] == "kspace_undersamp"],
        "combined_stress": df_pat[df_pat["family"] == "combined_stress"],
    }

    results: Dict[str, dict] = {}
    for scope_name, sub in scopes.items():
        # Average across seeds (and across conditions within scope) per (arch, patient_id)
        piv = (
            sub.groupby(["patient_id", "arch"], as_index=False)["macro_dice"]
            .mean()
            .pivot(index="patient_id", columns="arch", values="macro_dice")
        )
        piv = piv[list(MODEL_NAMES)].dropna()
        n_patients = len(piv)

        stat_f, p_f = friedmanchisquare(
            piv["BaselineUNet"].values,
            piv["FourierSegNet"].values,
            piv["HybridTransUNet"].values,
        )

        pairs = list(combinations(MODEL_NAMES, 2))
        raw_p = []
        pair_entries = []
        for a, b in pairs:
            va = piv[a].values
            vb = piv[b].values
            diff = vb - va  # positive means b > a
            if np.allclose(diff, 0.0):
                w_stat, p_val = 0.0, 1.0
            else:
                res = wilcoxon(vb, va, zero_method="wilcox", alternative="two-sided")
                w_stat, p_val = float(res.statistic), float(res.pvalue)
            sd = float(np.std(diff, ddof=1))
            cohen_d = float(np.mean(diff) / sd) if sd > 1e-12 else 0.0
            ci_lo, ci_hi = bootstrap_ci_mean_diff(diff, n_boot=1000, seed=42)
            raw_p.append(p_val)
            pair_entries.append(
                {
                    "pair": f"{b} - {a}",
                    "arch_a": a,
                    "arch_b": b,
                    "mean_a": round(float(np.mean(va)), 5),
                    "mean_b": round(float(np.mean(vb)), 5),
                    "mean_diff": round(float(np.mean(diff)), 5),
                    "ci95_low": round(ci_lo, 5),
                    "ci95_high": round(ci_hi, 5),
                    "cohens_d": round(cohen_d, 4),
                    "wilcoxon_stat": round(w_stat, 2),
                    "p_raw": float(p_val),
                }
            )

        adj_p = holm_bonferroni(raw_p)
        for entry, p_adj in zip(pair_entries, adj_p):
            entry["p_holm"] = float(p_adj)
            entry["significant_0_05"] = bool(p_adj < 0.05)

        results[scope_name] = {
            "n_patients": n_patients,
            "friedman_chi2": round(float(stat_f), 4),
            "friedman_p": float(p_f),
            "pairwise": pair_entries,
        }
    return results


def compute_pareto(df_summary: pd.DataFrame) -> dict:
    """Identify non-dominated architectures on 4D clinical-efficiency & 2D Dice-latency fronts."""
    rows = df_summary.to_dict(orient="records")

    def is_dominated(candidate: dict, others: List[dict], objs: List[Tuple[str, int]]) -> bool:
        # objs: (col_name, +1 for maximize / -1 for minimize)
        for other in others:
            if other["arch"] == candidate["arch"]:
                continue
            ge_all = all(
                (other[col] >= candidate[col] if sense > 0 else other[col] <= candidate[col])
                for col, sense in objs
            )
            gt_any = any(
                (other[col] > candidate[col] if sense > 0 else other[col] < candidate[col])
                for col, sense in objs
            )
            if ge_all and gt_any:
                return True
        return False

    objs_4d = [
        ("degraded_dice_mean", +1),
        ("stress_dice_mean", +1),
        ("latency_ms_mean", -1),
        ("mean_hd95_px", -1),
    ]
    objs_2d = [
        ("degraded_dice_mean", +1),
        ("latency_ms_mean", -1),
    ]

    front_4d = [r["arch"] for r in rows if not is_dominated(r, rows, objs_4d)]
    front_2d = [r["arch"] for r in rows if not is_dominated(r, rows, objs_2d)]

    return {
        "objectives_4d": ["degraded_dice_mean (max)", "stress_dice_mean (max)", "latency_ms_mean (min)", "mean_hd95_px (min)"],
        "pareto_optimal_4d": front_4d,
        "objectives_2d": ["degraded_dice_mean (max)", "latency_ms_mean (min)"],
        "pareto_optimal_2d": front_2d,
    }


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for arch in MODEL_NAMES:
        sub = df[df["arch"] == arch]
        clean = sub[sub["condition"] == "clean"]
        deg = sub[sub["condition"] != "clean"]
        stress = sub[sub["condition"] == "combined_clinical_stress"]
        cond_means = sub.groupby("condition")["macro_dice"].mean()

        clean_mean = float(clean["macro_dice"].mean())
        deg_mean = float(deg["macro_dice"].mean())
        stress_mean = float(stress["macro_dice"].mean())

        records.append(
            {
                "arch": arch,
                "params": int(sub["params"].iloc[0]),
                "model_size_mb": float(sub["model_size_mb"].iloc[0]),
                "macs_m": float(sub["macs_m"].iloc[0]),
                "latency_ms_mean": float(sub["latency_ms_mean"].iloc[0]),
                "latency_ms_p95": float(sub["latency_ms_p95"].iloc[0]),
                "throughput_sps": float(sub["throughput_sps"].iloc[0]),
                "clean_dice_mean": round(clean_mean, 5),
                "clean_dice_std": round(float(clean["macro_dice"].std(ddof=1)), 5),
                "degraded_dice_mean": round(deg_mean, 5),
                "degraded_dice_std": round(float(deg["macro_dice"].std(ddof=1)), 5),
                "overall_dice_mean": round(float(sub["macro_dice"].mean()), 5),
                "stress_dice_mean": round(stress_mean, 5),
                "min_cond_dice_mean": round(float(cond_means.min()), 5),
                "worst_condition": str(cond_means.idxmin()),
                "retention_ratio": round(deg_mean / max(clean_mean, 1e-8), 5),
                "clean_hd95_px": round(float(clean["hd95_px"].mean()), 3),
                "mean_hd95_px": round(float(sub["hd95_px"].mean()), 3),
                "mean_assd_px": round(float(sub["assd_px"].mean()), 3),
                "mean_ece": round(float(sub["ece"].mean()), 5),
                "mean_empty_pred_rate": round(float(sub["empty_pred_rate"].mean()), 5),
            }
        )
    return pd.DataFrame(records)


def plot_robustness_curves(df: pd.DataFrame, out_path: Path) -> None:
    colors = {
        "BaselineUNet": "#1f77b4",
        "FourierSegNet": "#d95f02",
        "HybridTransUNet": "#1b9e77",
    }
    markers = {
        "BaselineUNet": "o",
        "FourierSegNet": "s",
        "HybridTransUNet": "^",
    }
    families = [
        ("rician_noise", "Rician Magnitude Noise", ["clean", "rician_noise_low", "rician_noise_mid", "rician_noise_high"]),
        ("kspace_motion", "k-Space Motion Ghosting", ["clean", "kspace_motion_low", "kspace_motion_mid", "kspace_motion_high"]),
        ("bias_field", "B1 Bias Field Inhomogeneity", ["clean", "bias_field_low", "bias_field_mid", "bias_field_high"]),
        ("kspace_undersamp", "k-Space Undersampling", ["clean", "kspace_undersamp_low", "kspace_undersamp_mid", "kspace_undersamp_high"]),
    ]
    x_labels = ["Clean", "Low", "Mid", "High"]
    x_pos = np.arange(4)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), dpi=160, sharey=True)
    for ax, (_, title, conds) in zip(axes.ravel(), families):
        for arch in MODEL_NAMES:
            means, stds = [], []
            for c in conds:
                vals = df[(df["arch"] == arch) & (df["condition"] == c)]["macro_dice"].values
                means.append(float(np.mean(vals)))
                stds.append(float(np.std(vals, ddof=1)))
            ax.errorbar(
                x_pos,
                means,
                yerr=stds,
                label=arch,
                color=colors[arch],
                marker=markers[arch],
                linewidth=2.0,
                capsize=4,
            )
            # Annotate combined stress as dashed reference line
            stress_val = float(
                df[(df["arch"] == arch) & (df["condition"] == "combined_clinical_stress")][
                    "macro_dice"
                ].mean()
            )
            ax.axhline(stress_val, color=colors[arch], linestyle=":", alpha=0.45, linewidth=1.2)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_ylabel("Macro Dice")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=True,
        bbox_to_anchor=(0.5, 0.99),
        fontsize=10,
    )
    fig.suptitle(
        "Physics Degradation Robustness Curves (Mean +/- SD across 3 Seeds; dotted = Combined Stress)",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_frontier(df_summary: pd.DataFrame, pareto: dict, out_path: Path) -> None:
    colors = {
        "BaselineUNet": "#1f77b4",
        "FourierSegNet": "#d95f02",
        "HybridTransUNet": "#1b9e77",
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=160)

    for _, row in df_summary.iterrows():
        arch = row["arch"]
        is_p2 = arch in pareto["pareto_optimal_2d"]
        edge = "black" if is_p2 else "gray"
        lw = 2.2 if is_p2 else 1.0
        size = 240 if is_p2 else 160

        ax1.scatter(
            row["latency_ms_mean"],
            row["degraded_dice_mean"],
            s=size,
            color=colors[arch],
            edgecolors=edge,
            linewidths=lw,
            zorder=4,
            label=f"{arch} ({'Pareto' if is_p2 else 'Dominated'})",
        )
        ax1.annotate(
            f"{arch}\n({row['latency_ms_mean']:.1f} ms, {row['degraded_dice_mean']:.3f})",
            (row["latency_ms_mean"], row["degraded_dice_mean"]),
            textcoords="offset points",
            xytext=(0, -26 if row["degraded_dice_mean"] > 0.5 else 12),
            ha="center",
            fontsize=8.5,
        )

        is_p4 = arch in pareto["pareto_optimal_4d"]
        ax2.scatter(
            row["mean_hd95_px"],
            row["stress_dice_mean"],
            s=240 if is_p4 else 160,
            color=colors[arch],
            edgecolors="black" if is_p4 else "gray",
            linewidths=2.2 if is_p4 else 1.0,
            zorder=4,
        )
        ax2.annotate(
            f"{arch}\n(HD95 {row['mean_hd95_px']:.1f}px, Stress {row['stress_dice_mean']:.3f})",
            (row["mean_hd95_px"], row["stress_dice_mean"]),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
            fontsize=8.5,
        )

    # Connect 2D Pareto frontier
    p2_df = df_summary[df_summary["arch"].isin(pareto["pareto_optimal_2d"])].sort_values(
        "latency_ms_mean"
    )
    if len(p2_df) >= 2:
        ax1.plot(
            p2_df["latency_ms_mean"],
            p2_df["degraded_dice_mean"],
            linestyle="--",
            color="black",
            alpha=0.65,
            zorder=3,
        )

    ax1.set_title("Speed vs Mean Degraded Robustness", fontsize=11, fontweight="bold")
    ax1.set_xlabel("CPU Single-Slice Latency (ms)  [lower is better]")
    ax1.set_ylabel("Mean Degraded Macro Dice  [higher is better]")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="best", fontsize=8.5)

    ax2.set_title("Boundary Precision vs Worst-Case Clinical Stress", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Mean HD95 (px)  [lower is better]")
    ax2.set_ylabel("Combined Clinical Stress Dice  [higher is better]")
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("Multi-Objective Clinical & Hardware Pareto Frontier (2.5M Iso-Parameter)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap_126(df: pd.DataFrame, out_path: Path) -> None:
    cond_order = [c.name for c in CONDITIONS]
    df_p = df.copy()
    df_p["col"] = df_p["arch"] + "\n(s" + df_p["seed"].astype(str) + ")"
    col_order = [
        f"{arch}\n(s{seed})"
        for arch in MODEL_NAMES
        for seed in sorted(df["seed"].unique())
    ]
    piv = df_p.pivot(index="condition", columns="col", values="macro_dice")
    piv = piv.loc[cond_order, col_order]

    fig, ax = plt.subplots(figsize=(13.5, 7.8), dpi=160)
    im = ax.imshow(piv.values, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(col_order)))
    ax.set_xticklabels(col_order, fontsize=8.5)
    ax.set_yticks(np.arange(len(cond_order)))
    ax.set_yticklabels(cond_order, fontsize=9)

    for i in range(len(cond_order)):
        for j in range(len(col_order)):
            val = piv.values[i, j]
            txt_color = "white" if val < 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=7.5)

    # Vertical separators between architectures
    ax.axvline(2.5, color="white", linewidth=2.0)
    ax.axvline(5.5, color="white", linewidth=2.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Macro Dice", fontsize=10)
    ax.set_title("Complete 126-Run Experimental Matrix (14 Physics Conditions x 3 Architectures x 3 Seeds)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MATRIX_PATH)
    df_pat = pd.read_csv(PATIENT_SCORES_PATH)
    assert len(df) == 126, f"Expected 126 matrix rows, found {len(df)}"

    df_summary = build_summary(df)
    df_summary.to_csv(SUMMARY_PATH, index=False)

    stats = compute_paired_stats(df_pat)
    pareto = compute_pareto(df_summary)

    report = {
        "n_runs": int(len(df)),
        "n_test_patients": int(df_pat["patient_id"].nunique()),
        "summary_by_arch": df_summary.to_dict(orient="records"),
        "pareto": pareto,
        "statistical_tests": stats,
    }
    STATS_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    plot_robustness_curves(df, FIGURES_DIR / "robustness_curves.png")
    plot_pareto_frontier(df_summary, pareto, FIGURES_DIR / "pareto_frontier.png")
    plot_heatmap_126(df, FIGURES_DIR / "heatmap_126_runs.png")

    print(f"Saved summary to {SUMMARY_PATH}")
    print(f"Saved statistical & Pareto report to {STATS_REPORT_PATH}")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()
