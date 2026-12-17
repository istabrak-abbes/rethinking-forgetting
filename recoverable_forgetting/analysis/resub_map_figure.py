"""Main figure of the ICML paper, from raw JSON via generated/numbers.json + curves.

(a) map: content-free (WikiText) gap at k=8 vs peak direct gap (k<=32), one point per cell, dose sweeps as trajectories
(b) dose sweeps at the matched budget k=32, both probes
(c) zero-step log-prob advantage vs content-free gap (pre-registered predictor H2)
rank_figure (appendix): share of the restoring update's effect kept at rank r (resub_review repairrank)
Run: python -m recoverable_forgetting.analysis.resub_map_figure
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results/recoverable_forgetting")
NUM = Path("paper_icml2027/generated/numbers.json")
OUT = Path("paper_icml2027/figures")
CELLS = {  # prefix: (label, family, tuning, partial)
    "dbp": ("DBpedia", "classification", "LoRA", False),
    "agn": ("AG News", "classification", "LoRA", False),
    "qdbp": ("DBpedia (Qwen)", "classification", "LoRA", False),
    "fdbp": ("DBpedia (full FT)", "classification", "full", False),
    "gsm": ("GSM8K", "generative", "LoRA", True),
    "cpt": ("cont. pretraining", "generative", "LoRA", False),
    "alp": ("Alpaca", "generative", "LoRA", False),
    "falp": ("Alpaca (full FT)", "generative", "full", False),
    "mbpp": ("MBPP code", "generative", "LoRA", False),
    "dpo": ("DPO", "preference", "LoRA", True),
    "qalp": ("Alpaca (Qwen)", "generative", "LoRA", True),
}
COLORS = {"classification": "#d62728", "generative": "#1f77b4", "preference": "#9467bd"}
KS = [2, 4, 8, 16, 32, 64]
# panel (a) label positions in data units (hand-placed; thin leader lines connect them to their points)
LABEL_XY = {"agn": (0.70, 0.90), "dbp": (0.74, 0.66), "dpo": (0.54, 0.50), "qdbp": (0.36, 0.40), "fdbp": (0.05, 0.76),
            "gsm": (0.17, 0.84), "cpt": (0.15, 0.21), "alp": (0.15, 0.14), "falp": (0.15, 0.07), "mbpp": (0.15, 0.00),
            "qalp": (0.20, 0.30)}
DOSE_XY = {"Alp": (0.44, 0.585), "Fdbp": (0.12, 0.625), "Dbp": (0.50, 0.82)}


def _avgrank(a):
    a = np.asarray(a, float); o = np.argsort(a, kind="mergesort"); r = np.empty(len(a)); r[o] = np.arange(len(a))
    return np.array([r[a == v].mean() for v in a])


def main():
    S = json.loads(NUM.read_text())
    X = S["_cross_cell"]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 9.5})
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.7), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    dose = [d for d in S["_dose"] if (d["method"], d["steps"]) != ("Dbp", 3200)]   # lost plasticity, see resub_numbers
    DOSE_STYLE = {"Alp": ("Alpaca dose sweep (LoRA)", COLORS["generative"], "o"),
                  "Fdbp": ("DBpedia dose sweep (full FT)", COLORS["classification"], "s"),
                  "Dbp": ("DBpedia dose sweep (LoRA)", COLORS["classification"], "o")}

    # (a) the map, with the two dose sweeps as trajectories ---------------------------------
    ax = axs[0]
    BOX = dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85)
    for m, (lab, col, mk) in DOSE_STYLE.items():
        q = sorted([d for d in dose if d["method"] == m], key=lambda d: d["steps"])
        ax.plot([d["cf8"] for d in q], [d["dpk"] for d in q], color=col, lw=1, alpha=0.45, zorder=1)
        ax.scatter([d["cf8"] for d in q], [d["dpk"] for d in q], s=14, marker=mk, facecolor="white",
                   edgecolor=col, lw=0.8, zorder=2, label=lab)
        d = q[0]                                           # label the light end; heavy ends meet at the origin
        ax.annotate(f"{d['steps']} steps", (d["cf8"], d["dpk"]), xytext=DOSE_XY[m], fontsize=6, color=col, va="center",
                    ha="center", zorder=5, bbox=BOX, arrowprops=dict(arrowstyle="-", color=col, lw=0.4, shrinkA=0, shrinkB=2))
    for p, (lab, fam, tune, partial) in CELLS.items():
        c = S[p]; x, y = np.mean(c["cf8"]), np.mean(c["direct_peak"])
        kw = dict(color=COLORS[fam], ms=7, capsize=2, lw=1, zorder=3,
                  marker="s" if tune == "full" else "o", mfc="white" if partial else COLORS[fam])
        ax.errorbar(x, y, xerr=np.std(c["cf8"], ddof=1), yerr=np.std(c["direct_peak"], ddof=1), **kw)
        ax.annotate(lab + ("*" if partial else ""), (x, y), xytext=LABEL_XY[p], fontsize=7, va="center", zorder=5,
                    bbox=BOX, arrowprops=dict(arrowstyle="-", color="#888", lw=0.4, shrinkA=0, shrinkB=4))
    ax.set_xlim(-0.05, 1.0); ax.set_ylim(-0.05, 1.0)
    ax.set_xlabel("unrelated-text restoration gap (WikiText, $k$=8)"); ax.set_ylabel("direct savings gap (peak $k\\leq$32)")
    ax.set_title("(a) Settings at near-zero or reduced access")
    ax.legend(fontsize=6.5, loc="lower right", frameon=False)

    # (b) the three dose sweeps at one matched budget, k=32 for both probes -------------------
    ax = axs[1]
    for m, (lab, col, mk) in DOSE_STYLE.items():
        q = sorted([d for d in dose if d["method"] == m], key=lambda d: d["steps"])
        c = {"Alp": COLORS["generative"], "Fdbp": "#ff7f0e", "Dbp": COLORS["classification"]}[m]
        x = [d["steps"] for d in q]
        ax.plot(x, [d["d32"] for d in q], color=c, ls="--", marker=mk, ms=4, mfc="white", lw=1.4)
        ax.plot(x, [d["cf32"] for d in q], color=c, ls="-", marker=mk, ms=4, lw=1.8, label=lab.replace(" dose sweep", ""))
    ax.plot([], [], color="#555", ls="-", label="WikiText restudy"); ax.plot([], [], color="#555", ls="--", label="direct relearning")
    ax.set_xscale("log", base=2); ax.set_xticks([100, 200, 400, 800, 1600]); ax.set_xticklabels(["100", "200", "400", "800", "1600"])
    ax.minorticks_off(); ax.set_ylim(-0.05, 1.0)
    ax.set_xlabel("interference steps"); ax.set_ylabel("$A-B$ gap at $k$=32 (both probes)")
    ax.set_title("(b) Unrelated-text restoration fades first"); ax.grid(True, ls=":", alpha=0.5); ax.legend(fontsize=6.5, ncol=2, loc="upper right")

    # (c) zero-step predictor, map settings plus dose settings --------------------------------
    ax = axs[2]
    xs = []
    for p, (lab, fam, tune, partial) in CELLS.items():
        c = S[p]; x, y = np.mean(c["lp0"]), np.mean(c["cf8"]); xs.append(x)
        ax.errorbar(x, y, xerr=np.std(c["lp0"], ddof=1), yerr=np.std(c["cf8"], ddof=1), color=COLORS[fam],
                    marker="s" if tune == "full" else "o", mfc="white" if partial else COLORS[fam], ms=6, capsize=2, lw=1)
    assert int(X["PredN"]) == len(xs), (X["PredN"], len(xs))
    nd = 0
    for d in dose:
        if (d["method"], d["steps"]) in (("Alp", 800), ("Fdbp", 400), ("Dbp", 400)):
            continue                                      # these are the map's own cells
        lab, col, mk = DOSE_STYLE[d["method"]]
        ax.scatter(d["lp"], d["cf8"], s=14, marker=mk, facecolor="white", edgecolor=col, lw=0.8); nd += 1
    assert int(X["PredNDose"]) == len(xs) + nd, (X["PredNDose"], len(xs), nd)
    ax.text(0.03, 0.95, f"Spearman $\\rho$ = {float(X['PredRho']):.2f} ({len(xs)} settings)\n"
                        f"with dose settings: {float(X['PredRhoDose']):.2f} ({len(xs) + nd})",
            transform=ax.transAxes, va="top", fontsize=8)
    ax.set_xlabel("gold log-prob, $A-B$, before restudy (nats/token)"); ax.set_ylabel("unrelated-text restoration gap ($k$=8)")
    ax.set_title("(c) Likelihood advantage and restoration"); ax.grid(True, ls=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(OUT / "map_main_figure.pdf"); fig.savefig(OUT / "map_main_figure.png", dpi=170)
    # (c) repair rank: share of the full update's gap kept by a rank-r truncation ------------
    fig2, ax = plt.subplots(figsize=(4.6, 3.3))
    ranks = [1, 2, 4, 8, 16, "full"]; xr = np.arange(len(ranks))
    series = [("dbp_lora", "wikitext", "DBpedia (LoRA): WikiText", COLORS["classification"], "-", "o"),
              ("agn_lora", "wikitext", "AG News (LoRA): WikiText", "#ff7f0e", "-", "o"),
              ("fdbp_full", "wikitext", "DBpedia (full FT): WikiText, $k$=32", COLORS["classification"], "--", "s"),
              ("alp_lora", "direct_A", "Alpaca (LoRA): relearn $A$, $k$=32", COLORS["generative"], "-", "o")]
    for cell, arm, lab, col, ls, mk in series:
        runs = [json.loads(f.read_text()) for f in sorted((R / "resub_review/repairrank").glob(f"{cell}_seed??.json"))]
        if not runs:
            continue
        g = lambda rk: np.mean([next(x["A"] - x["B"] for x in r["rows"] if x["arm"] == arm and x["rank"] == rk) for r in runs])
        full = g("full")
        ax.plot(xr, [g(rk) / full for rk in ranks], color=col, ls=ls, marker=mk, ms=4, lw=1.8, label=lab)
    ax.axhline(1.0, color="#999", lw=0.8, ls=":")
    ax.set_xticks(xr); ax.set_xticklabels([str(r) for r in ranks]); ax.set_ylim(0, 1.12)
    ax.set_xlabel("rank kept per weight matrix"); ax.set_ylabel("share of the full update's $A-B$ gap")
    ax.set_title("Rank of the restudy update"); ax.grid(True, ls=":", alpha=0.5); ax.legend(fontsize=6.5, loc="lower right")
    fig2.tight_layout(); fig2.savefig(OUT / "rank_figure.pdf"); fig2.savefig(OUT / "rank_figure.png", dpi=150)
    print("rho", X["PredRho"], X["PredRhoDose"])


if __name__ == "__main__":
    main()
