"""Regenerate the three main-text result figures for the rebuttal revision.

Fixes a plotting error in the submitted figures: in Fig. 2b (withheld B), Fig. 2c
(base-correct) and Fig. 3a (direct A) the k=16 and k=32 means were dropped and the
remaining values shifted two budgets left.  Everything here is recomputed from the
raw per-seed JSONs, with +/-1 SD bands.  Adds:
  * Fig. 2b: withheld items not yet restudied (rebuttal_20261110/leakage.json)
  * Fig. 4c: zero-step gold-answer log-prob advantage (rebuttal_20261110/zerostep)

Run from the repo root:  python -m recoverable_forgetting.analysis.paper_revision_figures
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results/recoverable_forgetting")
OUT = Path("6a80f2b069dc0dc1fda4a34c/figures")
SEV = Path("paper_iclr2027/figures/fig_interference_severity.statistics.json")
RND_SEEDS = [42, 43, 44, 46, 47, 48, 49]
PRE_SEEDS = [42, 43, 44, 46, 47, 48, 49, 50, 51]
INT_SEEDS = [42, 43, 44, 46, 47, 48, 49]
BLUE, ORANGE, GREEN, GREY, RED = "#1f77b4", "#ff7f0e", "#2ca02c", "#7f7f7f", "#d62728"
KS = [2, 4, 8, 16, 32, 64, 128, 256]


def _avgrank(a):
    a = np.asarray(a, float); o = np.argsort(a, kind="mergesort"); r = np.empty(len(a)); r[o] = np.arange(len(a))
    return np.array([r[a == v].mean() for v in a])


def style():
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.fontsize": 8.5, "savefig.bbox": "tight", "savefig.dpi": 300})


def load(p):
    return json.loads(Path(p).read_text())


def curve(run, key="target_code"):
    d = {r["k"]: r[key]["greedy"] for r in run["restudy"]}
    return np.array([d[k] for k in KS])


def band(ax, Y, color, label, marker="o", dashed=False, x=None):
    x = np.arange(len(KS)) if x is None else x
    m, s = Y.mean(0), Y.std(0, ddof=1)
    ax.fill_between(x, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=color, alpha=0.15, lw=0)
    ax.plot(x, m, color=color, marker=marker, ms=5, lw=2, ls="--" if dashed else "-", label=label)
    return m


def kaxis(ax, ylabel="Access rate"):
    ax.set_xticks(range(len(KS))); ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlabel("Restudy Steps ($k$)"); ax.set_ylabel(ylabel); ax.set_ylim(-0.03, 1.05)
    ax.grid(True, ls=":", alpha=0.5)


def fig_randomized():
    base = R / "realknow_llama3b_randomized/realknow_memory"
    runs = {br: [load(base / f"llama-3.2-3b__realknow_{br}_seed{s}.json") for s in RND_SEEDS]
            for br in ("acquired", "novice")}
    fig, axs = plt.subplots(1, 3, figsize=(13, 2.85))
    # (a) stages
    ax = axs[0]
    stages = ["After\nAcquisition", "After\nInterference"]
    a = [np.mean([r["post_A"]["target_code"]["greedy"] for r in runs["acquired"]]),
         np.mean([r["post_B"]["target_code"]["greedy"] for r in runs["acquired"]])]
    b = [np.mean([r["post_A"]["target_code"]["greedy"] for r in runs["novice"]]),
         np.mean([r["post_B"]["target_code"]["greedy"] for r in runs["novice"]])]
    x = np.arange(2); w = 0.35
    for off, v, c, lab in [(-w / 2, a, BLUE, "Acquired $A$"), (w / 2, b, ORANGE, "Withheld $B$")]:
        bars = ax.bar(x + off, v, w, color=c, edgecolor="black", lw=0.6, label=lab)
        for bb, vv in zip(bars, v):
            ax.text(bb.get_x() + bb.get_width() / 2, vv + 0.02, f"{vv:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(stages); ax.set_ylim(0, 1.05); ax.set_ylabel("Access rate")
    ax.set_title("(a) Access rate across stages"); ax.legend(frameon=True); ax.grid(True, axis="y", ls=":", alpha=0.5)
    # (b) direct restudy + not-yet-restudied withheld items
    ax = axs[1]
    A = np.stack([curve(r) for r in runs["acquired"]]); B = np.stack([curve(r) for r in runs["novice"]])
    mA = band(ax, A, BLUE, "Acquired $A$"); mB = band(ax, B, ORANGE, "Withheld $B$ (all items)", marker="s", dashed=True)
    lk = load(R / "rebuttal_20261110/leakage.json")["two_set_seen_unseen"]
    ks_u = [2, 4, 8, 16, 32]
    U = np.array([[lk[str(s)]["novice"][str(k)]["acc_unseen"] for k in ks_u] for s in RND_SEEDS])
    band(ax, U, RED, "Withheld $B$, not yet restudied", marker="x", dashed=True, x=np.arange(len(ks_u)))
    i8 = KS.index(8)
    ax.annotate("", xy=(i8, mB[i8]), xytext=(i8, mA[i8]), arrowprops=dict(arrowstyle="<->", lw=1.2))
    ax.text(i8 + 0.12, 0.45, ha="left", s= f"$\\mathcal{{S}}(8)={mA[i8] - mB[i8]:.2f}$", fontsize=9)
    kaxis(ax); ax.set_title("(b) Direct restudy: acquired vs. withheld"); ax.legend(loc="lower right", fontsize=7.3, frameon=True, handlelength=1.6)
    # (c) pretrained knowledge
    ax = axs[2]
    pb = R / "realknow_llama3b/realknow_memory"
    PA = np.stack([curve(load(pb / f"llama-3.2-3b__realknow_acquired_seed{s}.json")) for s in PRE_SEEDS])
    PB = np.stack([curve(load(pb / f"llama-3.2-3b__realknow_novice_seed{s}.json")) for s in PRE_SEEDS])
    band(ax, PA, BLUE, "Base-correct"); band(ax, PB, GREY, "Base-incorrect", marker="^", dashed=True)
    kaxis(ax); ax.set_title("(c) Pretrained: base-correct vs. base-incorrect"); ax.legend(loc="lower right", frameon=True)
    fig.tight_layout(); fig.savefig(OUT / "figure1_randomized_protocol_results_rev.pdf")
    return {"A": A.mean(0).round(3).tolist(), "B": B.mean(0).round(3).tolist(),
            "B_unseen": U.mean(0).round(3).tolist(), "pre_A": PA.mean(0).round(3).tolist(),
            "pre_B": PB.mean(0).round(3).tolist(), "stages_A": np.round(a, 3).tolist(), "stages_B": np.round(b, 3).tolist()}


def fig_disjoint():
    base = R / "realknow_llama3b_interaction/realknow_interaction"
    runs = [load(base / f"llama-3.2-3b__realknow_interaction_seed{s}.json") for s in INT_SEEDS]
    get = lambda key: np.stack([[{r["k"]: r[key] for r in run["restudy"]}[k] for k in KS] for run in runs])
    D, J, Bd, Bj = get("acquired_direct"), get("acquired_disjoint"), get("novice_direct"), get("novice_disjoint")
    fig, axs = plt.subplots(1, 3, figsize=(13, 2.85))
    ax = axs[0]
    band(ax, D, BLUE, "$A$, direct"); band(ax, J, GREEN, "$A$, disjoint ($C$ only)", marker="D", dashed=True)
    band(ax, Bj, GREY, "$B$, disjoint", marker="s", dashed=True)
    kaxis(ax); ax.set_title("(a) Access rate on $A$: direct vs. disjoint"); ax.legend(loc="center right", frameon=True)
    ax = axs[1]
    i8 = KS.index(8)
    gd, gj = D[:, i8] - Bd[:, i8], J[:, i8] - Bj[:, i8]
    for xi, g, c, lab in [(0, gd, BLUE, "Direct"), (1, gj, GREEN, "Disjoint")]:
        ax.bar(xi, g.mean(), 0.5, color=c, alpha=0.75, edgecolor="black", lw=0.6, yerr=g.std(ddof=1), capsize=5)
        ax.scatter(xi + np.linspace(-0.08, 0.08, len(g)), g, color="black", s=18, zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Direct", "Disjoint"]); ax.set_ylim(0, 1.05)
    ax.set_ylabel("Gap $\\mathcal{S}(8)$"); ax.set_title("(b) Gap at $k=8$"); ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax = axs[2]
    from .realknow_figure import _load_semantic_runs, _stack_semantic
    sem = _load_semantic_runs(R / "semantic_holdout_llama3b/semantic_holdout")
    xs, SA = _stack_semantic(sem, "acquired_after_C"); _, SB = _stack_semantic(sem, "withheld_after_C")
    assert [int(v) for v in xs] == KS, xs
    band(ax, SA, BLUE, "Acquired"); band(ax, SB, RED, "Withheld", marker="s", dashed=True)
    kaxis(ax); ax.set_title("(c) Untrained wording (disjoint)"); ax.legend(loc="upper right", frameon=True)
    fig.tight_layout(); fig.savefig(OUT / "figure2_disjoint_restudy_untrained_wordings_rev.pdf")
    return {"direct_A": D.mean(0).round(3).tolist(), "disjoint_A": J.mean(0).round(3).tolist(),
            "gap8_direct": [round(gd.mean(), 3), round(gd.std(ddof=1), 3)],
            "gap8_disjoint": [round(gj.mean(), 3), round(gj.std(ddof=1), 3)],
            "semantic_A": SA.mean(0).round(3).tolist(), "semantic_n": len(SA)}


def fig_severity():
    sev = load(SEV)["severity"]
    depths = ["100", "400", "800", "1200"]
    acc = {d: np.array([r["after_interference"] for r in sev[d]]) for d in depths}
    gd = {d: np.array([r["budgets"]["8"]["direct"] for r in sev[d]]) for d in depths}
    gj = {d: np.array([r["budgets"]["8"]["disjoint"] for r in sev[d]]) for d in depths}
    lp = {}
    for d in depths:
        vals = []
        for r in sev[d]:
            z = load(R / f"rebuttal_20261110/zerostep/interference{d}_seed{r['seed']}.json")
            vals.append(z["A"]["gold_logprob_mean"] - z["B"]["gold_logprob_mean"])
        lp[d] = np.array(vals)
    fig, axs = plt.subplots(1, 3, figsize=(13, 2.85))
    x = np.arange(len(depths))
    ax = axs[0]
    m = [acc[d].mean() for d in depths]; s = [acc[d].std(ddof=1) for d in depths]
    bars = ax.bar(x, m, 0.5, yerr=s, capsize=4, color=RED, alpha=0.85, edgecolor="black", lw=0.6)
    for bb, v, e in zip(bars, m, s):
        ax.text(bb.get_x() + bb.get_width() / 2, v + e + 0.03, f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Access rate ($k=0$)"); ax.set_title("(a) Access rate after interference")
    ax = axs[1]
    w = 0.35
    for off, g, c, lab in [(-w / 2, gd, BLUE, "Direct"), (w / 2, gj, GREEN, "Disjoint")]:
        ax.bar(x + off, [g[d].mean() for d in depths], w, yerr=[g[d].std(ddof=1) for d in depths], capsize=4,
               color=c, edgecolor="black", lw=0.6, label=lab)
    ax.set_ylim(0, 1.2); ax.set_ylabel("Gap $\\mathcal{S}(8)$"); ax.set_title("(b) Gap after 8 restudy steps"); ax.legend()
    ax = axs[2]
    ax.bar(x, [lp[d].mean() for d in depths], 0.5, yerr=[lp[d].std(ddof=1) for d in depths], capsize=4,
           color="#9467bd", alpha=0.8, edgecolor="black", lw=0.6)
    for xi, d in enumerate(depths):
        ax.scatter(xi + np.linspace(-0.1, 0.1, len(lp[d])), lp[d], color="black", s=14, zorder=3)
    ax.set_ylabel("log $p$(gold): $A - B$ (nats/token)"); ax.set_title("(c) Answer likelihood advantage ($k=0$)")
    ax.set_ylim(0, None)
    for a in axs:
        a.set_xticks(x); a.set_xticklabels(depths); a.set_xlabel("Interference steps"); a.grid(True, axis="y", ls=":", alpha=0.5)
    fig.tight_layout(); fig.savefig(OUT / "figure3_interference_severity_rev.pdf")
    # rank correlation between zero-step advantage and k=8 gaps
    allx = np.concatenate([lp[d] for d in depths])
    def spearman(a, b):
        ra, rb = _avgrank(a), _avgrank(b)
        return float(np.corrcoef(ra, rb)[0, 1])
    out = {"lp_mean": {d: [round(lp[d].mean(), 2), round(lp[d].std(ddof=1), 2)] for d in depths},
           "spearman_lp_vs_disjoint_gap8_all": round(spearman(allx, np.concatenate([gj[d] for d in depths])), 2),
           "spearman_lp_vs_direct_gap8_all": round(spearman(allx, np.concatenate([gd[d] for d in depths])), 2)}
    deep = ["800", "1200"]
    out["spearman_lp_vs_disjoint_gap8_800_1200"] = round(spearman(np.concatenate([lp[d] for d in deep]),
                                                                  np.concatenate([gj[d] for d in deep])), 2)
    return out


def main():
    style()
    summary = {"randomized": fig_randomized(), "disjoint": fig_disjoint(), "severity": fig_severity()}
    (OUT / "revision_figures.statistics.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
