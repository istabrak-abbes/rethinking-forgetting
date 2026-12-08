"""Build the strict semantic-holdout figure and seed-bootstrap summary.

Every reported target prompt uses the evaluation template family, which is
absent from both phase-A acquisition and restudy.  The script refuses partial
runs or prompt-overlap violations before producing paper artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np


EXPECTED_SEEDS = (1, 2, 3, 4, 5, 42, 43)
BOOTSTRAP_SEED = 20260828
N_BOOTSTRAP = 100_000


def _load_runs(directory: Path) -> Dict[int, dict]:
    runs: Dict[int, dict] = {}
    for path in directory.glob("*.json"):
        run = json.loads(path.read_text())
        seed = run.get("config", {}).get("seed")
        if seed in EXPECTED_SEEDS and run.get("status") == "complete":
            if run["prompt_audit"]["train_evaluation_exact_overlap"] != 0:
                raise ValueError(f"train/evaluation overlap in {path}")
            runs[int(seed)] = run
    missing = sorted(set(EXPECTED_SEEDS) - set(runs))
    if missing:
        raise FileNotFoundError(f"missing complete semantic-holdout seeds: {missing}")
    return runs


def _interval(values: np.ndarray, rng: np.random.Generator) -> Tuple[float, float, float]:
    """Mean and percentile interval from a paired seed bootstrap."""
    if values.ndim != 1 or len(values) != len(EXPECTED_SEEDS):
        raise ValueError(f"expected one value per seed, got {values.shape}")
    indices = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    draws = values[indices].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi)


def _stack(runs: Dict[int, dict], field: str) -> Tuple[np.ndarray, np.ndarray]:
    rows = [runs[seed]["restudy"] for seed in EXPECTED_SEEDS]
    budgets = np.asarray([row["steps"] for row in rows[0]], dtype=float)
    if any([row["steps"] for row in seed_rows] != budgets.tolist()
           for seed_rows in rows[1:]):
        raise ValueError("restudy budgets differ across seeds")
    return budgets, np.asarray([[row[field] for row in seed_rows]
                                for seed_rows in rows], dtype=float)


def summarize(runs: Dict[int, dict]) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    summary = {
        "seeds": list(EXPECTED_SEEDS),
        "n_seeds": len(EXPECTED_SEEDS),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "n_bootstrap": N_BOOTSTRAP,
        "train_evaluation_exact_overlap": 0,
    }
    for label, phase, target in (
        ("base_A", "base", "A"),
        ("base_B", "base", "B"),
        ("base_C", "base", "C"),
        ("post_A_acquired_A", "post_A", "A"),
        ("post_A_withheld_B", "post_A", "B"),
        ("post_A_acquired_C", "post_A", "C"),
        ("post_B_acquired_A", "post_B", "A"),
        ("post_B_withheld_B", "post_B", "B"),
        ("post_B_acquired_C", "post_B", "C"),
    ):
        values = np.asarray([runs[s][phase][target]["greedy"]
                             for s in EXPECTED_SEEDS])
        mean, lo, hi = _interval(values, rng)
        summary[label] = {"mean": mean, "ci95": [lo, hi],
                          "per_seed": values.tolist()}
    for target in ("A", "B", "C"):
        values = np.asarray([runs[s]["post_B"][target]["reach"]
                             for s in EXPECTED_SEEDS])
        mean, lo, hi = _interval(values, rng)
        summary[f"post_B_reach8_{target}"] = {
            "mean": mean, "ci95": [lo, hi], "per_seed": values.tolist()}
    dbpedia = np.asarray([runs[s]["b_task_acc"] for s in EXPECTED_SEEDS])
    mean, lo, hi = _interval(dbpedia, rng)
    summary["dbpedia_accuracy"] = {
        "mean": mean, "ci95": [lo, hi], "per_seed": dbpedia.tolist()}

    curves = {}
    fields = (
        "acquired_direct", "withheld_direct", "acquired_after_C",
        "withheld_after_C", "direct_disjoint_interaction",
        "disjoint_final_gap", "disjoint_gain_gap",
    )
    for field in fields:
        budgets, values = _stack(runs, field)
        curve = []
        for budget, column in zip(budgets, values.T):
            mean, lo, hi = _interval(column, rng)
            curve.append({"steps": int(budget), "mean": mean,
                          "ci95": [lo, hi], "per_seed": column.tolist()})
        curves[field] = curve

    # Direct gaps were not persisted explicitly, so compute them as paired
    # seed-level differences rather than subtracting marginal intervals.
    budgets, acquired = _stack(runs, "acquired_direct")
    _, withheld = _stack(runs, "withheld_direct")
    direct_gap = []
    direct_gain_gap = []
    baseline_gap = np.asarray([
        runs[s]["post_B"]["A"]["greedy"] - runs[s]["post_B"]["B"]["greedy"]
        for s in EXPECTED_SEEDS
    ])
    for budget, column in zip(budgets, (acquired - withheld).T):
        mean, lo, hi = _interval(column, rng)
        direct_gap.append({"steps": int(budget), "mean": mean,
                           "ci95": [lo, hi], "per_seed": column.tolist()})
        gain = column - baseline_gap
        mean, lo, hi = _interval(gain, rng)
        direct_gain_gap.append({"steps": int(budget), "mean": mean,
                                "ci95": [lo, hi], "per_seed": gain.tolist()})
    curves["direct_final_gap"] = direct_gap
    curves["direct_gain_gap"] = direct_gain_gap
    summary["curves"] = curves
    return summary


def build_figure(runs: Dict[int, dict], summary: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8.8,
        "axes.titlesize": 9.4,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    })
    blue, grey = "#2864b7", "#7c828b"
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.75), sharey=True)

    panels = (
        (axes[0], "acquired_direct", "withheld_direct",
         "(a) Direct target restudy", "direct_final_gap"),
        (axes[1], "acquired_after_C", "withheld_after_C",
         "(b) Disjoint $C$-only restudy", "disjoint_final_gap"),
    )
    for ax, acquired_field, withheld_field, title, gap_field in panels:
        budgets, acquired = _stack(runs, acquired_field)
        _, withheld = _stack(runs, withheld_field)
        for row in acquired:
            ax.plot(budgets, row, color=blue, alpha=0.16, lw=0.75)
        for row in withheld:
            ax.plot(budgets, row, color=grey, alpha=0.14, lw=0.7,
                    linestyle="--")
        ax.plot(budgets, acquired.mean(axis=0), color=blue, lw=2.2,
                marker="o", markersize=3.4, label="acquired $A$")
        ax.plot(budgets, withheld.mean(axis=0), color=grey, lw=2.0,
                linestyle="--", marker="s", markerfacecolor="white",
                markersize=3.4, label="withheld $B$")
        row8 = next(row for row in summary["curves"][gap_field]
                    if row["steps"] == 8)
        # Paired sample SD describes between-checkpoint variability, not a CI.
        sd8 = float((acquired[:, budgets == 8] - withheld[:, budgets == 8]).std(ddof=1))
        ax.text(0.02, 1.02,
                rf"$\Delta_8={row8['mean']:.2f}\pm{sd8:.2f}$",
                transform=ax.transAxes, va="bottom", color="#25282d", fontsize=7)
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 8, 32, 128, 256])
        ax.set_xticklabels(["2", "8", "32", "128", "256"])
        ax.set_xlim(1.7, 300)
        ax.set_ylim(-0.03, 1.02)
        ax.set_title(title + "\n", loc="left", fontweight="bold", pad=7)
        ax.set_xlabel("restudy microbatches $k$ (log scale)")
        ax.grid(axis="y", color="#d9dde3", lw=0.55, alpha=0.75)
        ax.axvline(8, color="#555b64", lw=.7, ls=":")
        ax.legend(frameon=False, loc="upper right", handlelength=2.2)
    axes[0].set_ylabel("held-out-template target recall")
    fig.tight_layout(w_pad=1.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    from .figures import save_paper_figure
    save_paper_figure(fig, output, height=2.75)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path("results/recoverable_forgetting/semantic_holdout_llama3b/semantic_holdout"))
    parser.add_argument(
        "--output", type=Path,
        default=Path("paper_iclr2027/figures/fig_semantic_holdout.png"))
    parser.add_argument(
        "--summary", type=Path,
        default=Path("results/recoverable_forgetting/semantic_holdout_llama3b/semantic_holdout_summary.json"))
    args = parser.parse_args(argv)
    runs = _load_runs(args.results_dir)
    summary = summarize(runs)
    build_figure(runs, summary, args.output)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2))
    print(f"figure -> {args.output}")
    print(f"summary -> {args.summary}")
    for field in ("direct_final_gap", "direct_gain_gap",
                  "disjoint_final_gap", "disjoint_gain_gap"):
        row = next(x for x in summary["curves"][field] if x["steps"] == 8)
        print(field, f"{row['mean']:.6f}",
              f"[{row['ci95'][0]:.6f}, {row['ci95'][1]:.6f}]")


if __name__ == "__main__":
    main()
