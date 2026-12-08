"""Compact mean-and-SD summary for the static ICLR manuscript.

Chart contract: Which low-budget comparisons retain an acquisition advantage,
and how much do the paired effects vary across runs? A horizontal dot-and-SD
plot shows means +/- one sample SD, not uncertainty in the mean or a
significance test. One row per Llama-3.2-3B comparison at k=8, sourced from
the existing audited main-figure statistics, without pooling experiments or
recomputing intervals. Five acquired-minus-novice gaps precede a separated
direct-minus-disjoint interaction (not another restoration gap).

Blue circles identify observational evidence, orange squares randomized
acquisition, and a neutral diamond the interaction. Shape distinguishes groups
without color. Protocols differ and rows are not independent replications; no
effect-size ranking or equivalence claim. Export at 5.5 inches as vector PDF
and 300-dpi PNG; inspect standalone output and final manuscript placement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_rows(source: Path):
    summary = json.loads(source.read_text())
    factorial = summary["interaction"]["budgets"]["8"]
    semantic = next(row for row in summary["semantic"]["curves"]["disjoint_final_gap"]
                    if row["steps"] == 8)
    specs = (
        ("Pretrained answers", "observational", summary["headline"]["savings_by_budget"]["8"]),
        ("Randomized acquisition", "randomized", summary["randomized"]["savings_by_budget"]["8"]),
        ("Factorial: direct restudy", "randomized", factorial["direct_acquisition_advantage"]),
        ("Factorial: disjoint restudy", "randomized", factorial["disjoint_acquisition_advantage"]),
        ("Untrained template: disjoint", "randomized", semantic),
        ("Direct minus disjoint\n(interaction)", "interaction", factorial["acquisition_by_restudy_interaction"]),
    )
    rows = []
    for label, kind, stat in specs:
        mean, (lo, hi) = stat["mean"], stat["ci95"]
        if not np.isfinite([mean, lo, hi]).all() or not lo <= mean <= hi:
            raise ValueError(f"invalid interval for {label}")
        if not np.isclose(mean, np.mean(stat["per_seed"])):
            raise ValueError(f"mean disagrees with paired seeds: {label}")
        values = np.asarray(stat["per_seed"], dtype=float)
        if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
            raise ValueError(f"sample SD requires multiple finite seeds: {label}")
        rows.append({"label": label, "kind": kind, "mean": mean,
                     "sd": float(values.std(ddof=1)),
                     "ci95": [lo, hi], "per_seed": stat["per_seed"]})
    return rows


def build_figure(source: Path, output: Path):
    rows = load_rows(source)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(5.5, 2.15))
        fig.subplots_adjust(left=.345, right=.755, bottom=.21, top=.88)
        positions = [5.5, 4.6, 3.7, 2.8, 1.9, .35]
        styles = {"observational": ("#0072B2", "o"),
                  "randomized": ("#D55E00", "s"),
                  "interaction": ("#555555", "D")}
        ax.axvline(0, color="#777777", linewidth=.8, linestyle=(0, (3, 3)))
        ax.axhline(1.1, color="#dddddd", linewidth=.7)
        for y, row in zip(positions, rows):
            color, marker = styles[row["kind"]]
            mean, sd = row["mean"], row["sd"]
            ax.errorbar(mean, y, xerr=sd, fmt=marker,
                        color=color, markersize=4.3, capsize=2, linewidth=1.25)
            fmt = lambda x: f"{x + 1e-10:.2f}"
            ax.text(1.04, y, f"{fmt(mean)} ± {fmt(sd)}",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=7.5)
        ax.text(1.04, 6.25, "Mean ± SD", transform=ax.get_yaxis_transform(),
                va="center", fontsize=7.5, color="#444444")
        ax.set(yticks=positions, yticklabels=[row["label"] for row in rows],
               ylim=(-.35, 6.1), xlim=(-.23, 1.0), xticks=[-.2, 0, .2, .4, .6, .8, 1.0],
               xlabel="Recall gap at 8 restudy microbatches")
        ax.tick_params(axis="y", length=0, pad=7, labelsize=7.5)
        ax.tick_params(axis="x", length=3, labelsize=7)
        ax.xaxis.label.set_size(7.5)
        for spine in ("top", "left", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        output.parent.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png"):
            fig.savefig(output.with_suffix(f".{extension}"), dpi=300)
        plt.close(fig)
    output.with_suffix(".statistics.json").write_text(json.dumps({
        "source": str(source), "budget": 8, "rows": rows,
        "interval": "plotted mean +/- sample SD across paired seeds; ddof=1",
        "ci95": "original confidence intervals retained as audit metadata only",
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source", type=Path, default=Path(
        "paper_iclr2027/figures/fig_realknow_counterfactual.statistics.json"))
    parser.add_argument("--output", type=Path, default=Path(
        "paper_iclr2027/figures/fig_uncertainty_summary.pdf"))
    args = parser.parse_args()
    build_figure(args.source, args.output)


if __name__ == "__main__":
    main()
