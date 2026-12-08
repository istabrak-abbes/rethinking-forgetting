"""Auditable severity figure and table rows from all five paired seeds."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

SEEDS = (100, 101, 102, 103, 104)
DEPTHS = (100, 400, 800, 1200)
DOSES = (200, 400, 800, 1200)


def load_campaign(root, axis, depth):
    folder = root / f"{axis}_{depth}" / "realknow_interaction"
    rows = []
    for seed in SEEDS:
        path = folder / f"llama-3.2-3b__realknow_interaction_seed{seed}.json"
        raw = path.read_bytes()
        d = json.loads(raw)
        cfg = d["config"]
        assert cfg["seed"] == seed and d["design"] == "randomized_interaction"
        assert cfg["n_train_steps"] == (depth if axis == "interference" else 400)
        assert cfg["method_kwargs"]["rk_phase_a_steps"] == (600 if axis == "interference" else depth)
        a0 = d["post_B"]["acquired_A"]["greedy"]
        b0 = d["post_B"]["novice_B"]["greedy"]
        budgets = {}
        for c in d["restudy"]:
            assert c["k"] not in budgets
            direct = c["acquired_direct"] - c["novice_direct"]
            disjoint = c["acquired_disjoint"] - c["novice_disjoint"]
            budgets[c["k"]] = {"direct": direct, "disjoint": disjoint,
                               "direct_gain": direct - a0 + b0, "disjoint_gain": disjoint - a0 + b0}
        assert set(budgets) == {2, 4, 8, 16, 32, 64, 128, 256}
        rows.append({"seed": seed, "after_acquisition": d["post_A"]["acquired_A"]["greedy"],
                     "after_interference": a0, "withheld_after_interference": b0,
                     "dbpedia_training_pool": d["b_task_acc"], "budgets": budgets,
                     "source": str(path), "sha256": hashlib.sha256(raw).hexdigest()})
    return rows


def cell(values):
    return f"${statistics.mean(values):.2f}\\pm{statistics.stdev(values):.2f}$"


def build(root, output, tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    severity = {depth: load_campaign(root, "interference", depth) for depth in DEPTHS}
    doses = {dose: load_campaign(root, "severity", dose) for dose in DOSES}
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.8, "axes.labelsize": 8,
                         "legend.fontsize": 7.6, "xtick.labelsize": 7.6, "ytick.labelsize": 7.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(5.9, 2.25), sharex=True)
    blue, orange, grey = "#2864b7", "#c77826", "#69717c"
    x = np.array(DEPTHS)

    def series(ax, values, color, marker, label):
        y = np.array(values).T
        for row in y:
            ax.plot(x, row, color=color, lw=.7, alpha=.28)
        ax.plot(x, y.mean(0), color=color, marker=marker, ms=4.2, lw=2.2,
                ls="--" if marker == "s" else "-", label=label,
                markerfacecolor="white" if marker == "s" else color,
                markeredgecolor=color, zorder=5)
        return y

    series(axes[0], [[r["after_acquisition"] for r in severity[d]] for d in DEPTHS], grey, "s", "after acquisition")
    series(axes[0], [[r["after_interference"] for r in severity[d]] for d in DEPTHS], blue, "o", "after interference")
    for kind, color, marker in (("direct", grey, "s"), ("disjoint", orange, "^")):
        series(axes[1], [[r["budgets"][8][kind] for r in severity[d]] for d in DEPTHS], color, marker, kind)
    series(axes[2], [[r["dbpedia_training_pool"] for r in severity[d]] for d in DEPTHS], blue, "o", "after interference")
    for ax, title, ylabel in zip(
            axes,
            ("(a) Factual access", "(b) Recovery at $k=8$",
             "(c) DBpedia accuracy"),
            ("greedy recall $A$", r"$\mathcal{S}(8) = A_8 - B_8$",
             "accuracy (before restudy)")):
        ax.set_title(title, loc="left", fontweight="bold", pad=5)
        ax.set_ylim(-.04, 1.04)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.set_yticklabels(["0", "", "0.5", "", "1"])
        ax.set_xticks(DEPTHS, ["100", "400", "800", "1200"])
        ax.set_xlabel("DBpedia microbatches")
        ax.set_ylabel(ylabel, labelpad=2)
        ax.grid(axis="y", lw=.55, color="#e3e6ea")
        ax.axhline(0, color="#555555", lw=.5)
    axes[0].legend(frameon=True, framealpha=.92, edgecolor="none",
                   loc="center right", handlelength=1.5, borderpad=.3)
    axes[1].legend(frameon=True, framealpha=.92, edgecolor="none",
                   loc="lower left", handlelength=1.5, borderpad=.3)
    # A mean over a bimodal seed distribution is not representative on its
    # own: name the runs that failed to learn the interfering task.
    db = np.array([[r["dbpedia_training_pool"] for r in severity[d]]
                   for d in DEPTHS])
    for xi, d in enumerate(DEPTHS):
        fails = int((db[xi] < 0.5).sum())
        if fails:
            axes[2].annotate(f"{fails}/{len(SEEDS)} seeds\nfail to learn",
                             (x[xi], db[xi].mean()), xytext=(-6, -26),
                             textcoords="offset points", ha="right",
                             fontsize=7.2, color="#69717c")
    axes[2].text(.04, .06, "training-pool probe", transform=axes[2].transAxes,
                 fontsize=7.2, color="#69717c")
    fig.subplots_adjust(left=.075, right=.99, bottom=.22, top=.84, wspace=.42)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.035)
    fig.savefig(output.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=.035)
    plt.close(fig)
    output.with_suffix(".statistics.json").write_text(json.dumps({"severity": severity, "acquisition_dose": doses}, indent=2) + "\n")
    tables.mkdir(parents=True, exist_ok=True)
    for name, campaign in (("severity", severity), ("acquisition_dose", doses)):
        lines = ["% Generated by analysis/severity_figure.py; mean +/- sample SD over seeds 100--104."]
        for depth, rows in campaign.items():
            cells = [cell([r[key] for r in rows]) for key in ("after_acquisition", "after_interference")]
            cells += [cell([r["budgets"][8][key] for r in rows]) for key in ("direct", "disjoint")]
            lines.append(str(depth) + " & " + " & ".join(cells) + r" \\")
        (tables / f"{name}_rows.tex").write_text("\n".join(lines) + "\n\\bottomrule\n")
    lines = ["% Generated; paired gain gaps and training-pool DBpedia accuracy."]
    for depth, rows in severity.items():
        cells = [cell([r["budgets"][8][key] for r in rows]) for key in ("direct_gain", "disjoint_gain")]
        cells.append(cell([r["dbpedia_training_pool"] for r in rows]))
        lines.append(str(depth) + " & " + " & ".join(cells) + r" \\")
    (tables / "severity_gain_rows.tex").write_text("\n".join(lines) + "\n\\bottomrule\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", type=Path, default=Path("results/recoverable_forgetting"))
    p.add_argument("--output", type=Path, default=Path("paper_iclr2027/figures/fig_interference_severity.pdf"))
    p.add_argument("--tables", type=Path, default=Path("paper_iclr2027/generated"))
    args = p.parse_args()
    build(args.results_root, args.output, args.tables)
