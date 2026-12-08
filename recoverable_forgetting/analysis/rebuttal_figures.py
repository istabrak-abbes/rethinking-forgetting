"""Rebuttal (j6Ja): Fig. 2b/2c and Fig. 3a/3c redrawn with +/-1 SD bands and
thin per-seed lines. Fig. 2b adds withheld items NOT yet seen in restudy
(from rebuttal_leakage.json). Existing results only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .realknow_figure import (_load_branches, _load_interaction, _curves, _load_semantic_runs,
                              _stack_semantic, PRETRAINED_SEEDS, RANDOMIZED_SEEDS, INTERACTION_SEEDS)

R = Path("results/recoverable_forgetting")
OUT = Path("figures/rebuttal")
BLUE, GREY, ORANGE, RED = "#2864b7", "#6d747e", "#c77826", "#b8323a"


def band(ax, x, Y, color, label, dashed=False, marker="o"):
    for y in Y:
        ax.plot(x, y, color=color, lw=0.6, alpha=0.35, ls="--" if dashed else "-")
    m, s = Y.mean(0), Y.std(0, ddof=1)
    ax.fill_between(x, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=color, alpha=0.15, lw=0)
    ax.plot(x, m, color=color, lw=2.2, marker=marker, ms=4, ls="--" if dashed else "-", label=label)


def fmt(ax, title):
    ax.set_xscale("log", base=2); ax.set_xticks([2, 8, 32, 128, 256]); ax.set_xticklabels(["2", "8", "32", "128", "256"])
    ax.set_ylim(-0.03, 1.03); ax.axvline(8, color="#999", ls=":", lw=0.8)
    ax.set_xlabel("restudy microbatches $k$"); ax.set_ylabel("access rate")
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold"); ax.legend(fontsize=7.5, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(8.2, 6.4)); axs = axs.ravel()
    rnd = _load_branches(R / "realknow_llama3b_randomized/realknow_memory", RANDOMIZED_SEEDS)
    x, A = _curves(rnd[s]["acquired"] for s in RANDOMIZED_SEEDS)
    _, B = _curves(rnd[s]["novice"] for s in RANDOMIZED_SEEDS)
    band(axs[0], x, A, BLUE, "acquired A"); band(axs[0], x, B, GREY, "withheld B (all)", dashed=True, marker="s")
    lk = json.loads((R / "rebuttal_20261110/leakage.json").read_text())["two_set_seen_unseen"]
    ks = [2, 4, 8, 16, 32]
    U = np.array([[lk[str(s)]["novice"][str(k)]["acc_unseen"] for k in ks] for s in RANDOMIZED_SEEDS])
    band(axs[0], np.array(ks, float), U, RED, "withheld B, items not yet restudied", dashed=True, marker="x")
    fmt(axs[0], "Fig. 2b  Direct restudy (7 seeds)")
    pre = _load_branches(R / "realknow_llama3b/realknow_memory", PRETRAINED_SEEDS)
    x, A = _curves(pre[s]["acquired"] for s in PRETRAINED_SEEDS)
    _, B = _curves(pre[s]["novice"] for s in PRETRAINED_SEEDS)
    band(axs[1], x, A, BLUE, "base-correct"); band(axs[1], x, B, GREY, "base-incorrect", dashed=True, marker="s")
    fmt(axs[1], "Fig. 2c  Pretrained (9 seeds)")
    it = _load_interaction(R / "realknow_llama3b_interaction/realknow_interaction", INTERACTION_SEEDS)
    x = np.array([r["k"] for r in it[INTERACTION_SEEDS[0]]["restudy"]], float)
    D = np.array([[r["acquired_direct"] for r in it[s]["restudy"]] for s in INTERACTION_SEEDS])
    J = np.array([[r["acquired_disjoint"] for r in it[s]["restudy"]] for s in INTERACTION_SEEDS])
    JB = np.array([[r["novice_disjoint"] for r in it[s]["restudy"]] for s in INTERACTION_SEEDS])
    band(axs[2], x, D, BLUE, "A, direct restudy"); band(axs[2], x, J, ORANGE, "A, disjoint restudy (C only)")
    band(axs[2], x, JB, GREY, "B, disjoint restudy", dashed=True, marker="s")
    fmt(axs[2], "Fig. 3a  Direct vs disjoint (7 seeds)")
    sem = _load_semantic_runs(R / "semantic_holdout_llama3b/semantic_holdout")
    x, A = _stack_semantic(sem, "acquired_after_C"); _, B = _stack_semantic(sem, "withheld_after_C")
    band(axs[3], x, A, BLUE, "acquired"); band(axs[3], x, B, GREY, "withheld", dashed=True, marker="s")
    fmt(axs[3], "Fig. 3c  Untrained wording, disjoint (7 seeds)")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_fig3_errorbars.pdf"); fig.savefig(OUT / "fig2_fig3_errorbars.png", dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
