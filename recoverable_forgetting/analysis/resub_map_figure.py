"""Main figure of the ICML paper, from raw JSON via generated/numbers.json + curves.

(a) map: content-free (WikiText) gap at k=8 vs peak direct gap (k<=32), one point per cell
(b) zero-step log-prob advantage vs content-free gap (pre-registered predictor H2)
(c) same task (DBpedia), two tunings: LoRA = format loss, full FT = degraded memory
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
    "gsm": ("GSM8K", "generative", "LoRA", False),
    "cpt": ("cont. pretraining", "generative", "LoRA", False),
    "alp": ("Alpaca", "generative", "LoRA", False),
    "falp": ("Alpaca (full FT)", "generative", "full", False),
    "mbpp": ("MBPP code", "generative", "LoRA", False),
    "dpo": ("DPO", "preference", "LoRA", True),
    "qalp": ("Alpaca (Qwen)", "generative", "LoRA", True),
}
COLORS = {"classification": "#d62728", "generative": "#1f77b4", "preference": "#9467bd"}
KS = [2, 4, 8, 16, 32, 64]


def _avgrank(a):
    a = np.asarray(a, float); o = np.argsort(a, kind="mergesort"); r = np.empty(len(a)); r[o] = np.arange(len(a))
    return np.array([r[a == v].mean() for v in a])


def main():
    S = json.loads(NUM.read_text())
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 9.5})
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.7))
    ax = axs[0]
    ax.axvspan(0.30, 1.0, color="#d62728", alpha=0.05); ax.axvspan(-0.05, 0.10, color="#1f77b4", alpha=0.05)
    ax.text(0.62, 0.02, "format loss", color="#d62728", fontweight="bold", ha="center")
    ax.text(0.025, 0.86, "degraded\nmemory", color="#1f77b4", fontweight="bold", ha="center", va="top")
    for p, (lab, fam, tune, partial) in CELLS.items():
        c = S[p]; x, y = np.mean(c["cf8"]), np.mean(c["direct_peak"])
        kw = dict(color=COLORS[fam], ms=7, capsize=2, lw=1,
                  marker="s" if tune == "full" else "o", mfc="white" if partial else COLORS[fam])
        ax.errorbar(x, y, xerr=np.std(c["cf8"], ddof=1), yerr=np.std(c["direct_peak"], ddof=1), **kw)
        ax.annotate(lab + ("*" if partial else ""), (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7)
    ax.set_xlim(-0.05, 1.0); ax.set_ylim(-0.05, 0.9)
    ax.set_xlabel("content-free restoration gap (WikiText, $k$=8)"); ax.set_ylabel("direct savings gap (peak $k\\leq$32)")
    ax.set_title("(a) Which kind of forgetting?")
    ax.text(0.99, 0.01, "○ partial forgetting   ■ full FT", transform=ax.transAxes, ha="right", fontsize=7, color="#555")

    ax = axs[1]
    xs, ys = [], []
    for p, (lab, fam, tune, partial) in CELLS.items():
        c = S[p]; x, y = np.mean(c["lp0"]), np.mean(c["cf8"]); xs.append(x); ys.append(y)
        ax.errorbar(x, y, xerr=np.std(c["lp0"], ddof=1), yerr=np.std(c["cf8"], ddof=1), color=COLORS[fam],
                    marker="s" if tune == "full" else "o", mfc="white" if partial else COLORS[fam], ms=6, capsize=2, lw=1)
    r = _avgrank
    rho = float(S["_cross_cell"]["PredRho"])          # same value as the paper's \\predRho macro
    assert int(S["_cross_cell"]["PredN"]) == len(xs), (S["_cross_cell"]["PredN"], len(xs))
    ax.text(0.03, 0.95, f"Spearman $\\rho$ = {rho:.2f} ({len(xs)} cells)", transform=ax.transAxes, va="top")
    ax.set_xlabel("gold log-prob, $A-B$, before restudy (nats/token)"); ax.set_ylabel("content-free restoration gap ($k$=8)")
    ax.set_title("(b) Predictable without retraining"); ax.grid(True, ls=":", alpha=0.5)

    ax = axs[2]
    curves = {
        "LoRA": (R / "rebuttal_20261110/restorers", R / "realknow_llama3b_interaction/realknow_interaction", [42, 43, 44, 46, 47, 48, 49], "#d62728"),
        "full FT": (R / "resub_map/llama3b_full_dbpedia/restorers", R / "resub_map/llama3b_full_dbpedia/full/realknow_interaction",
                    [42, 43, 44, 46, 47], "#1f77b4"),
    }
    ks = [2, 4, 8, 16, 32]
    x = np.arange(len(ks))
    for name, (rd, fd, seeds, col) in curves.items():
        W, D, B = [], [], []
        for s in seeds:
            rr = {(q["arm"], q["k"]): q for q in json.loads((rd / f"seed{s}.json").read_text())["restudy"]}
            ff = {q["k"]: q for q in json.loads(next(fd.glob(f"*seed{s}.json")).read_text())["restudy"]}
            W.append([rr[("wikitext", k)]["A"] for k in ks]); D.append([ff[k]["acquired_direct"] for k in ks])
            B.append([ff[k]["novice_direct"] for k in ks])
        ax.plot(x, np.mean(D, 0), color=col, lw=2, marker="o", ms=4, label=f"{name}: restudy $A$")
        ax.plot(x, np.mean(W, 0), color=col, lw=2, ls="--", marker="s", ms=4, label=f"{name}: restudy WikiText")
        ax.plot(x, np.mean(B, 0), color=col, lw=1, ls=":", label=f"{name}: never-learned $B$")
    ax.set_xticks(x); ax.set_xticklabels(ks); ax.set_xlabel("restudy steps $k$"); ax.set_ylabel("access rate")
    ax.set_ylim(-0.03, 1.0); ax.grid(True, ls=":", alpha=0.5); ax.legend(fontsize=6.8, loc="upper left")
    ax.set_title("(c) Same task (DBpedia), LoRA vs. full FT")
    fig.tight_layout()
    fig.savefig(OUT / "map_main_figure.pdf"); fig.savefig(OUT / "map_main_figure.png", dpi=170)
    print("rho", round(rho, 3))


if __name__ == "__main__":
    main()
