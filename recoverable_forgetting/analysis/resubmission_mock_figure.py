"""Mock main figure for the resubmission ("which kind of forgetting?").

Uses the two cells that exist (DBpedia SFT and Alpaca SFT @1e-3, Llama-3.2-3B LoRA,
7 seeds each); everything else in the planned map is drawn as a placeholder.
Run: python -m recoverable_forgetting.analysis.resubmission_mock_figure
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

R = Path("results/recoverable_forgetting")
RB = R / "rebuttal_20261110"
OUT = Path("figures/resubmission"); OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 43, 44, 46, 47, 48, 49]
KS = [2, 4, 8, 16, 32]


def load(p):
    return json.loads(Path(p).read_text())


def restorer_curves(d):
    """wikitext A, B curves and k0 log-prob advantage, per seed."""
    A, B, lp = [], [], []
    for s in SEEDS:
        r = load(d / f"seed{s}.json")
        rows = {(x["arm"], x["k"]): x for x in r["restudy"]}
        A.append([rows[("wikitext", k)]["A"] for k in KS]); B.append([rows[("wikitext", k)]["B"] for k in KS])
        lp.append(r["k0"]["A"]["gold_logprob_mean"] - r["k0"]["B"]["gold_logprob_mean"])
    return np.array(A), np.array(B), np.array(lp)


def direct_curves(d):
    A, B = [], []
    for s in SEEDS:
        r = load(d / f"llama-3.2-3b__realknow_interaction_seed{s}.json")
        rows = {x["k"]: x for x in r["restudy"]}
        A.append([rows[k]["acquired_direct"] for k in KS]); B.append([rows[k]["novice_direct"] for k in KS])
    return np.array(A), np.array(B)


cells = {
    "DBpedia SFT (classification)": dict(
        rest=RB / "restorers", direct=R / "realknow_llama3b_interaction/realknow_interaction", color="#d62728"),
    "Alpaca SFT, LR 1e-3 (instruction)": dict(
        rest=RB / "restorers_alpaca_s800_lr0.001_acqfix_full",
        direct=RB / "generative/alpaca_s800_lr0.001_acqfix_full/realknow_interaction", color="#1f77b4"),
}
stats = {}
for name, c in cells.items():
    wa, wb, lp = restorer_curves(c["rest"]); da, db = direct_curves(c["direct"])
    i8 = KS.index(8)
    cf = wa[:, i8] - wb[:, i8]                      # content-free gap, k=8
    dg = (da - db).max(axis=1)                      # peak direct gap, k<=32 (per seed)
    stats[name] = dict(wa=wa, wb=wb, da=da, db=db, cf=cf, dg=dg, lp=lp, color=c["color"])

plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 10})
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.9))

# (a) the map
ax = axs[0]
ax.add_patch(Rectangle((0.3, 0), 0.75, 1.05, color="#d62728", alpha=0.06, lw=0))
ax.add_patch(Rectangle((-0.05, 0.1), 0.15, 0.95, color="#1f77b4", alpha=0.06, lw=0))
ax.add_patch(Rectangle((-0.05, -0.05), 0.15, 0.15, color="#7f7f7f", alpha=0.10, lw=0))
ax.text(0.68, 0.06, "FORMAT LOSS", color="#d62728", fontsize=8, ha="center", fontweight="bold")
ax.text(0.025, 0.95, "DEGRADED\nMEMORY", color="#1f77b4", fontsize=8, ha="center", va="top", fontweight="bold")
ax.text(0.025, 0.035, "ERASURE", color="#555", fontsize=7, ha="center", fontweight="bold")
for name, st in stats.items():
    ax.scatter(st["cf"], st["dg"], color=st["color"], s=14, alpha=0.4)
    ax.errorbar(st["cf"].mean(), st["dg"].mean(), xerr=st["cf"].std(ddof=1), yerr=st["dg"].std(ddof=1),
                color=st["color"], marker="o", ms=8, capsize=3, label=name)
planned = ["GSM8K SFT", "MBPP code SFT", "GRPO (GSM8K)", "cont. pretraining", "AG News SFT",
           "full FT ×2", "Qwen3 ×6", "Llama-8B ×2"]
ax.text(0.98, 0.98, "planned cells:\n" + "\n".join(planned), transform=ax.transAxes, ha="right", va="top",
        fontsize=7, color="#777", bbox=dict(fc="white", ec="#ccc", ls="--"))
ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("content-free restoration gap (WikiText restudy, $k$=8)")
ax.set_ylabel("direct savings gap (peak, $k\\leq$32)")
ax.set_title("(a) Which kind of forgetting?"); ax.legend(loc="center right", fontsize=7.5, frameon=True)

# (b) zero-step predictor
ax = axs[1]
for name, st in stats.items():
    ax.scatter(st["lp"], st["cf"], color=st["color"], s=22)
ax.set_xlabel("gold log-prob, $A-B$, before restudy (nats/token)")
ax.set_ylabel("content-free restoration gap ($k$=8)")
ax.set_title("(b) Zero-training predictor (2 of ~16 cells)")
ax.set_xlim(-0.5, 7); ax.set_ylim(-0.05, 1.05); ax.grid(True, ls=":", alpha=0.5)
ax.text(6.8, 0.04, "more cells → test predictor", fontsize=7.5, color="#777", ha="right")

# (c) the contrast
ax = axs[2]
x = np.arange(len(KS))
for name, st in stats.items():
    c = st["color"]; short = name.split(" (")[0].split(",")[0]
    ax.plot(x, st["da"].mean(0), color=c, lw=2, marker="o", ms=4, label=f"{short}: restudy $A$")
    ax.plot(x, st["wa"].mean(0), color=c, lw=2, ls="--", marker="s", ms=4, label=f"{short}: restudy WikiText")
    ax.plot(x, st["db"].mean(0), color=c, lw=1, ls=":", alpha=0.7, label=f"{short}: withheld $B$")
ax.set_xticks(x); ax.set_xticklabels(KS); ax.set_xlabel("restudy steps $k$"); ax.set_ylabel("access rate on $A$ (or $B$)")
ax.set_ylim(-0.03, 1.0); ax.grid(True, ls=":", alpha=0.5)
ax.set_title("(c) Same failure, different recovery"); ax.legend(fontsize=6.8, loc="upper left", frameon=True)

fig.tight_layout()
fig.savefig(OUT / "mock_main_figure.pdf"); fig.savefig(OUT / "mock_main_figure.png", dpi=170)
print({n: dict(cf=round(float(s["cf"].mean()), 3), dg=round(float(s["dg"].mean()), 3),
               lp=round(float(s["lp"].mean()), 2)) for n, s in stats.items()})
