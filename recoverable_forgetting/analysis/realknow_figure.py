"""Build the paper's main restoration-savings figure from JSON results.

The four panels expose every completed seed rather than plotting a small
illustrative subset. Budgets count SFT microbatches (two microbatches per
optimizer update in the LoRA runs), not unique examples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .semantic_holdout_figure import (
    EXPECTED_SEEDS as SEMANTIC_SEEDS,
    _load_runs as _load_semantic_runs,
    _stack as _stack_semantic,
)
from .realknow_headline import summarize as summarize_paired


PRETRAINED_SEEDS = (42, 43, 44, 46, 47, 48, 49, 50, 51)
RANDOMIZED_SEEDS = (42, 43, 44, 46, 47, 48, 49)
INTERACTION_SEEDS = RANDOMIZED_SEEDS


def _load_branches(directory: Path, seeds: Sequence[int]) -> Dict[int, Dict[str, dict]]:
    wanted = set(seeds)
    runs: Dict[int, Dict[str, dict]] = {seed: {} for seed in seeds}
    for path in directory.glob("*.json"):
        data = json.loads(path.read_text())
        branch = data.get("branch")
        seed = data.get("config", {}).get("seed")
        if seed in wanted and branch in {"acquired", "novice"} and data.get("restudy"):
            if str(branch) in runs[int(seed)]:
                raise ValueError(f"duplicate {branch} result for seed {seed} in {directory}")
            runs[int(seed)][str(branch)] = data
    missing = [(seed, branch) for seed in seeds for branch in ("acquired", "novice")
               if branch not in runs[seed]]
    if missing:
        raise FileNotFoundError(f"missing paired result files in {directory}: {missing}")
    return runs


def _load_interaction(directory: Path, seeds: Sequence[int]) -> Dict[int, dict]:
    wanted = set(seeds)
    runs: Dict[int, dict] = {}
    for path in directory.glob("*.json"):
        data = json.loads(path.read_text())
        seed = data.get("config", {}).get("seed")
        if (seed in wanted and data.get("design") == "randomized_interaction"
                and data.get("restudy")):
            runs[int(seed)] = data
    missing = [seed for seed in seeds if seed not in runs]
    if missing:
        raise FileNotFoundError(f"missing interaction results in {directory}: {missing}")
    return runs


def _curve(run: Mapping) -> Tuple[np.ndarray, np.ndarray]:
    rows = run["restudy"]
    return (np.asarray([row["k"] for row in rows], dtype=float),
            np.asarray([row["target_code"]["greedy"] for row in rows], dtype=float))


def _curves(runs: Iterable[Mapping]) -> Tuple[np.ndarray, np.ndarray]:
    parsed = [_curve(run) for run in runs]
    budgets = parsed[0][0]
    if any(not np.array_equal(budgets, x) for x, _ in parsed[1:]):
        raise ValueError("restudy budgets differ across seeds")
    return budgets, np.stack([y for _, y in parsed])


def _band(ax, budgets, values, *, color, marker, dashed=False):
    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1)
    ax.fill_between(budgets, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1),
                    color=color, alpha=0.13, lw=0)
    ax.plot(budgets, mean, color=color, marker=marker, markersize=4.6, lw=2.6,
            ls="--" if dashed else "-", zorder=5,
            markerfacecolor="white" if dashed else color, markeredgecolor=color)
    return mean, sd


def _gap_arrow(ax, x, y_low, y_high, text):
    ax.annotate("", (x, y_high), (x, y_low), zorder=7,
                arrowprops=dict(arrowstyle="<->", color="#1f2329", lw=1.4,
                                shrinkA=0, shrinkB=0))
    ax.text(x * 1.22, (y_low + y_high) / 2, text, fontsize=8.6,
            color="#1f2329", va="center", ha="left", zorder=7,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none",
                      alpha=0.88))


def _curve_label(ax, x, y, text, color, above=True):
    ax.text(x, y, text, color=color, fontsize=8.8, fontweight="bold",
            ha="left", va="bottom" if above else "top", zorder=6)


def _subtitle(ax, text):
    ax.text(0.025, 0.965, text, transform=ax.transAxes, va="top", ha="left",
            fontsize=7.8, color="#5a616b", zorder=6)


def _format_axis(ax, title: str, ylabel: str) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 8, 32, 128, 256])
    ax.set_xticklabels(["2", "8", "32", "128", "256"])
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "", "0.5", "", "1"])
    ax.set_xlabel("restudy microbatches $k$ (log scale)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold", pad=6)
    ax.grid(axis="y", color="#e6e9ed", lw=0.6)


def build_figure(results_root: Path, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    headline = _load_branches(
        results_root / "realknow_llama3b" / "realknow_memory", PRETRAINED_SEEDS)
    randomized = _load_branches(
        results_root / "realknow_llama3b_randomized" / "realknow_memory",
        RANDOMIZED_SEEDS)
    interaction = _load_interaction(
        results_root / "realknow_llama3b_interaction" / "realknow_interaction",
        INTERACTION_SEEDS)
    semantic = _load_semantic_runs(
        results_root / "semantic_holdout_llama3b" / "semantic_holdout")
    headline_stats = json.loads((results_root / "realknow_llama3b" /
                                "realknow_memory/headline_summary.json").read_text())
    randomized_stats = summarize_paired(
        results_root / "realknow_llama3b_randomized/realknow_memory",
        seeds=RANDOMIZED_SEEDS)
    interaction_stats = json.loads((results_root / "realknow_llama3b_interaction" /
                                   "realknow_interaction/summary.json").read_text())
    semantic_stats = json.loads((results_root / "semantic_holdout_llama3b" /
                                "semantic_holdout_summary.json").read_text())

    plt.rcParams.update({
        "font.size": 8.8,
        "axes.titlesize": 10,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    })
    # One message per panel, in the order of the results section. Bands are
    # +/- 1 sample SD across seeds; curve labels are written directly on the
    # data; the headline statistic S(8) is drawn as the vertical distance
    # between the curves at the prespecified budget.
    blue, grey, teal = "#2864b7", "#6d747e", "#c77826"
    fig, axes2d = plt.subplots(2, 2, figsize=(5.9, 5.2))
    axes = axes2d.ravel()
    fig.subplots_adjust(left=0.085, right=0.99, top=0.94, bottom=0.085,
                        hspace=0.52, wspace=0.28)

    def recall_panel(ax, runs, seeds, title, ylabel, labels, label_pos):
        budgets, acquired = _curves(runs[seed]["acquired"] for seed in seeds)
        _, novice = _curves(runs[seed]["novice"] for seed in seeds)
        mean_a, _ = _band(ax, budgets, acquired, color=blue, marker="o")
        mean_b, _ = _band(ax, budgets, novice, color=grey, marker="s",
                          dashed=True)
        gaps = acquired[:, budgets == 8] - novice[:, budgets == 8]
        k8 = int(np.where(budgets == 8)[0][0])
        _gap_arrow(ax, 8.0, mean_b[k8], mean_a[k8],
                   rf"$\mathcal{{S}}(8) = {float(gaps.mean()):.2f}"
                   rf" \pm {float(gaps.std(ddof=1)):.2f}$")
        _curve_label(ax, *label_pos[0], labels[0], blue, above=True)
        _curve_label(ax, *label_pos[1], labels[1], grey, above=False)
        _format_axis(ax, title, ylabel)

    recall_panel(
        axes[0], randomized, RANDOMIZED_SEEDS,
        "(a) Randomized acquisition", "recall",
        ("acquired $A$", "withheld $B$"),
        ((2.05, 0.50), (11.0, 0.04)))

    # (b) Direct vs disjoint restudy, at the prespecified k=8 only: at larger
    # budgets direct restudy teaches B while disjoint never presents it, so a
    # full-curve comparison would invite a misleading crossover.
    ax = axes[1]
    budgets = np.asarray([row["k"] for row in
                          interaction[INTERACTION_SEEDS[0]]["restudy"]],
                         dtype=float)
    direct_gap = np.stack([
        np.asarray([row["acquired_direct"] - row["novice_direct"]
                    for row in interaction[seed]["restudy"]])
        for seed in INTERACTION_SEEDS])
    disjoint_gap = np.stack([
        np.asarray([row["acquired_disjoint"] - row["novice_disjoint"]
                    for row in interaction[seed]["restudy"]])
        for seed in INTERACTION_SEEDS])
    k8 = budgets == 8
    paired = np.column_stack((direct_gap[:, k8].ravel(),
                              disjoint_gap[:, k8].ravel()))
    for j, color in ((0, "#454b54"), (1, teal)):
        ax.bar(j, paired[:, j].mean(), width=0.58, color=color, alpha=0.9,
               zorder=2)
    ax.set_xticks([0, 1], ["direct restudy\nof the targets",
                           "disjoint restudy\n(other facts only)"])
    ax.set_xlim(-0.7, 1.7)
    ax.set_ylim(0, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "", "0.5", "", "1"])
    ax.set_ylabel(r"$\mathcal{S}(8) = A_8 - B_8$")
    ax.set_title("(b) Without target rehearsal", loc="left",
                 fontweight="bold", pad=6)
    ax.grid(axis="y", color="#e6e9ed", lw=0.6)

    # (c) Untrained evaluation template after disjoint restudy of C.
    ax = axes[2]
    semantic_budgets, semantic_acquired = _stack_semantic(
        semantic, "acquired_after_C")
    _, semantic_withheld = _stack_semantic(semantic, "withheld_after_C")
    mean_a, _ = _band(ax, semantic_budgets, semantic_acquired, color=blue,
                      marker="o")
    mean_b, _ = _band(ax, semantic_budgets, semantic_withheld, color=grey,
                      marker="s", dashed=True)
    sk8 = semantic_budgets == 8
    sgaps = semantic_acquired[:, sk8] - semantic_withheld[:, sk8]
    i8 = int(np.where(semantic_budgets == 8)[0][0])
    _gap_arrow(ax, 8.0, mean_b[i8], mean_a[i8],
               rf"$\mathcal{{S}}(8) = {float(sgaps.mean()):.2f}"
               rf" \pm {float(sgaps.std(ddof=1)):.2f}$")
    _curve_label(ax, 2.05, 0.30, "acquired $A$", blue, above=True)
    _curve_label(ax, 44.0, 0.095, "withheld $B$", grey, above=True)
    _format_axis(ax, "(c) Untrained template",
                 "recall, untrained template")

    # (d) Observational pretrained-knowledge comparison (supporting evidence).
    recall_panel(
        axes[3], headline, PRETRAINED_SEEDS,
        "(d) Pretrained answers (observational)", "recall",
        ("base-correct $A$", "base-incorrect $B$"),
        ((2.05, 0.33), (16.0, 0.06)))

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight",
                pad_inches=0.05)
    output.with_suffix(".statistics.json").write_text(json.dumps({
        "headline": headline_stats, "randomized": randomized_stats,
        "interaction": interaction_stats, "semantic": semantic_stats,
    }, indent=2) + "\n")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path,
                        default=Path("results/recoverable_forgetting"))
    parser.add_argument("--output", type=Path,
                        default=Path("paper_iclr2027/figures/fig_realknow_counterfactual.png"))
    args = parser.parse_args(argv)
    build_figure(args.results_root, args.output)
    print(f"figure -> {args.output}")


if __name__ == "__main__":
    main()
