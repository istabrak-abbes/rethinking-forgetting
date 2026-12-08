"""Make a paper-ready version of the recovery/likelihood audit figure."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research-evaluations/recovery-likelihood-2026-09-17/bin_summary.csv"
OUT = ROOT / "research-evaluations/recovery-likelihood-2026-09-17/recovery_vs_likelihood_paper"
COLORS = {"A": "#2166AC", "B": "#5B6770"}

def main():
    rows = list(csv.DictReader(DATA.open()))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True,
                             gridspec_kw={"wspace": 0.08, "top": .69, "bottom": .27,
                                          "left": .09, "right": .98})
    for ax, study, title in zip(axes, ("direct", "disjoint"),
                                ("Direct restudy", "Disjoint restudy")):
        for cond, label, marker, ls in (("A", "Acquired", "o", "-"),
                                        ("B", "Withheld", "s", "--")):
            rr = [r for r in rows if r["study"] == study and r["condition"] == cond
                  and r["well_supported"] == "True"]
            x = np.array([float(r["bin_center"]) for r in rr])
            y = np.array([float(r["mean_seed_probability"]) for r in rr])
            sd = np.array([float(r["sd_seed_probability"]) if r["sd_seed_probability"] else 0 for r in rr])
            c = COLORS[cond]
            ax.fill_between(x, np.clip(y-sd, 0, 1), np.clip(y+sd, 0, 1), color=c, alpha=.14, lw=0)
            ax.plot(x, y, color=c, lw=1.8, ls=ls, marker=marker, ms=4.2,
                    mfc=c if cond == "A" else "white", mec=c, label=label)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=5)
        ax.set_xlim(-18.2, .2); ax.set_ylim(-.02, 1.02)
        ax.set_xticks([-16, -12, -8, -4, 0]); ax.set_yticks([0, .25, .5, .75, 1])
        ax.set_yticklabels(["0", "25", "50", "75", "100"])
        ax.grid(axis="y", color="#DCE3E8", lw=.55); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#7B8790")
        ax.tick_params(length=3, colors="#53616B")
        ax.set_xlabel("Pre-restudy gold log likelihood (nats/token)\nmore negative = lower likelihood", labelpad=5)
    axes[0].set_ylabel("Recovery probability (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", frameon=False, ncol=2,
               bbox_to_anchor=(.06, .855), borderaxespad=0,
               handlelength=2.2, columnspacing=1.1)
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.08)
    fig.savefig(OUT.with_suffix(".svg"), bbox_inches="tight", pad_inches=.08)
    fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=.08)
    print(OUT.with_suffix('.pdf'))

if __name__ == "__main__":
    main()
