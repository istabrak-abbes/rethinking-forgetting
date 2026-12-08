"""Create simplified main-paper Figures 2 and 3.

The plots intentionally foreground one comparison per panel and use the saved
figure-statistics artifacts only; no experiment is rerun here.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "6a80f2b069dc0dc1fda4a34c/figures"


def _style():
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#D9DEE7",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.8,
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def _mean_sd(xs):
    xs = np.asarray(xs, dtype=float)
    return float(xs.mean()), float(xs.std(ddof=1))


def fig2():
    d = json.loads((FIG / "fig_realknow_counterfactual.statistics.json").read_text())
    diag = d["interaction"]["diagnostics"]

    # The direct/disjoint k=8 comparison is taken from the same audited artifact.
    i = d["interaction"]["budgets"]["8"]
    direct = _mean_sd(np.asarray(i["acquired_direct"]["per_seed"])
                      - np.asarray(i["novice_direct"]["per_seed"]))
    disjoint = _mean_sd(np.asarray(i["acquired_disjoint"]["per_seed"])
                        - np.asarray(i["novice_disjoint"]["per_seed"]))

    blue, orange, gray = "#2567B1", "#D77A20", "#4C5663"
    fig, ax = plt.subplots(1, 2, figsize=(7.25, 3.12), gridspec_kw={"wspace": 0.38})

    # Stage plot: randomized acquisition, then common interference.
    stages = ["Before\nacquisition", "After\nacquisition", "After\ninterference"]
    acquired = [diag["post_A_novice_B"], diag["post_A_acquired_A"], diag["post_B_acquired_A"]]
    withheld = [diag["post_A_novice_B"], diag["post_A_novice_B"], diag["post_B_novice_B"]]
    x = np.arange(3); w = .32
    ax[0].bar(x-w/2, acquired, w, color=blue, label="acquired A")
    ax[0].bar(x+w/2, withheld, w, color="#AAB1BB", label="withheld B")
    ax[0].set_xticks(x, stages)
    ax[0].set_ylim(0, 1.05)
    ax[0].set_ylabel("Target recall")
    ax[0].set_title("Interference suppresses acquired facts")
    ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.01),
                 ncol=2, handlelength=1.4, columnspacing=.8)
    ax[0].text(2, acquired[2]+.05, "0.04", ha="center", color=blue, fontsize=9)
    ax[0].text(2, withheld[2]+.05, "0.00", ha="center", color=gray, fontsize=9)

    labels = ["Direct\n(restudy A or B)", "Disjoint\n(restudy C only)"]
    vals = [direct[0], disjoint[0]]
    sds = [direct[1], disjoint[1]]
    x = np.arange(2)
    bars = ax[1].bar(x, vals, width=.54, color=[blue, orange], alpha=.92)
    ax[1].axhline(0, color="#555", lw=.8)
    ax[1].set_xticks(x, labels)
    ax[1].set_ylim(0, 1.0)
    ax[1].set_ylabel("Recall gap at k=8")
    ax[1].set_title("Disjoint restudy preserves the gap")
    for b, v in zip(bars, vals):
        ax[1].text(b.get_x()+b.get_width()/2, v+.025, f"{v:.2f}",
                   ha="center", va="bottom", fontsize=10, color="#1F2329")
    fig.savefig(FIG / "fig2_new.pdf")
    fig.savefig(FIG / "fig2_new.png")
    plt.close(fig)


def fig3():
    d = json.loads((FIG / "fig_interference_severity.statistics.json").read_text())
    s = d["severity"]
    depths = np.array(sorted(map(int, s)), dtype=int)
    post = np.array([_mean_sd([z["after_interference"] for z in s[str(k)]]) for k in depths])
    gaps = np.array([_mean_sd([z["budgets"]["8"]["direct"] -
                               z["budgets"]["8"]["direct_gain"] -
                               (z["after_interference"] - z["withheld_after_interference"])
                               for z in s[str(k)]]) for k in depths])
    # The saved severity rows already contain direct gains; final direct gap is
    # direct_gain + post-interference baseline gap.
    gaps = np.array([_mean_sd([z["budgets"]["8"]["direct"] -
                               z["withheld_after_interference"] for z in s[str(k)]])
                     for k in depths])
    db = np.array([_mean_sd([z["dbpedia_training_pool"] for z in s[str(k)]]) for k in depths])

    blue, orange, gray = "#2567B1", "#D77A20", "#687386"
    fig, ax = plt.subplots(1, 2, figsize=(7.25, 3.05), gridspec_kw={"wspace": .35})
    x = np.arange(len(depths))
    ax[0].errorbar(x, [v[0] for v in post], yerr=[v[1] for v in post],
                   color=blue, marker="o", lw=2.7, capsize=3, label="after interference")
    ax[0].axhline(0, color="#555", lw=.8)
    ax[0].set_xticks(x, [str(k) for k in depths])
    ax[0].set_ylim(-.03, .72)
    ax[0].set_xlabel("DBpedia interference microbatches")
    ax[0].set_ylabel("Acquired-set recall")
    ax[0].set_title("Same near-zero greedy recall")
    ax[0].text(.03, .08, "800 and 1,200: mean recall = 0", transform=ax[0].transAxes,
               fontsize=8.7, color=gray)

    ax[1].errorbar(x, [v[0] for v in gaps], yerr=[v[1] for v in gaps],
                   color=orange, marker="o", lw=2.7, capsize=3, label="recovery gap")
    ax[1].axhline(0, color="#555", lw=.8)
    ax[1].set_xticks(x, [str(k) for k in depths])
    ax[1].set_ylim(-.05, .95)
    ax[1].set_xlabel("DBpedia interference microbatches")
    ax[1].set_ylabel("Recall gap after 8 restudy microbatches")
    ax[1].set_title("But recovery differs at k=8")
    ax[1].text(2, gaps[2, 0] + .12, "0.50", ha="center", fontsize=9, color=orange)
    ax[1].text(3, gaps[3, 0] + .12, "0.22", ha="center", fontsize=9, color=orange)
    fig.savefig(FIG / "fig3_new.pdf")
    fig.savefig(FIG / "fig3_new.png")
    plt.close(fig)


if __name__ == "__main__":
    _style()
    fig2()
    fig3()
