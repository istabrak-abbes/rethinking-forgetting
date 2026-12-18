"""All figures of the ICML paper, drawn at print size from raw JSON and generated/numbers.json.

One colour per concept in every figure: taught A blue, withheld B grey, WikiText green,
relearning orange, restudy of the co-taught set C purple. No titles inside the figures.
Run from the repo root:  python -m recoverable_forgetting.analysis.icml_figures [--only main design ...]
"""
import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from . import paper_revision_figures as old
from .resub_numbers import _dose_cell, dose_cells

R = Path("results/recoverable_forgetting")
NUM = Path("paper_icml2027/generated/numbers.json")
OUT = Path("paper_icml2027/figures")
FULL, COL = 6.75, 3.25                                   # ICML text and column width, inches
TAUGHT, HELD, WIKI, RELEARN, CSET, INK = "#0072B2", "#6E6E6E", "#009E73", "#D55E00", "#AA4499", "#222222"
KS = old.KS


def style():
    for w in ("regular", "bold", "italic", "bolditalic"):
        f = subprocess.run(["kpsewhich", f"texgyretermes-{w}.otf"], capture_output=True, text=True).stdout.strip()
        if f:
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["TeX Gyre Termes", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False,
        "legend.handlelength": 1.8, "lines.linewidth": 1.4, "lines.markersize": 3.6, "pdf.fonttype": 42,
        "axes.labelpad": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf"); plt.close(fig); print("wrote", OUT / f"{name}.pdf")


def tag(ax, s, x=0.0, y=1.03):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="left")


def band(ax, x, Y, color, marker, ls="-", label=None, mfc=None):
    Y = np.asarray(Y, float); m, s = Y.mean(0), Y.std(0, ddof=1)
    ax.fill_between(x, np.clip(m - s, -0.04, 1), np.clip(m + s, 0, 1), color=color, alpha=0.15, lw=0)
    ax.plot(x, m, color=color, marker=marker, ls=ls, mfc=mfc or color, label=label)
    return m


def unit(ax, lo=-0.04):
    ax.set_ylim(lo, 1.04); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
    ax.grid(axis="y", color="#E4E4E4", lw=0.5); ax.set_axisbelow(True)


def budget(ax, ks=KS):
    ax.set_xscale("log", base=2); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks]); ax.minorticks_off()
    ax.set_xlabel("restudy steps $k$")


# ---------------------------------------------------------------------------------------------
def fig_design():
    fig, ax = plt.subplots(figsize=(FULL, 1.4)); fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, FULL); ax.set_ylim(0, 1.4); ax.axis("off")

    def box(x, y, w, h, s, ec=INK, fc="white", ls="-", color=INK, **kw):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", ec=ec, fc=fc, lw=0.9, ls=ls))
        ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", color=color, linespacing=1.15, fontsize=7.6, **kw)

    def arrow(x0, y0, x1, y1, color=INK):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=color, shrinkA=0, shrinkB=0, mutation_scale=7))

    def head(x, s):
        ax.text(x, 1.31, s, ha="center", va="center", fontsize=7.8, fontweight="bold")
    ys = [0.88, 0.48, 0.08]; h = 0.32
    head(0.48, "Facts"); head(1.69, "Random split"); head(2.97, "Post-training"); head(4.40, "Three probes"); head(6.01, "Taught vs. withheld")
    box(0.03, 0.36, 0.90, 0.56, "450 questions\nthe model\ngets wrong")
    for y, s, c, f, ls in ((ys[0], "$A$: taught", TAUGHT, "#E3F0F8", "-"), (ys[1], "$C$: taught", CSET, "#F6E9F4", "-"),
                           (ys[2], "$B$: withheld", HELD, "#F1F1F1", "--")):
        box(1.25, y, 0.88, h, s, ec=c, fc=f, ls=ls, color=c); arrow(0.96, 0.64, 1.22, y + h / 2); arrow(2.16, y + h / 2, 2.42, 0.64)
    box(2.45, 0.30, 1.04, 0.68, "one model, one\ninterference run;\naccess to $A$ falls\nto (near) zero")
    for y, s, c, f in ((ys[0], "restudy WikiText", WIKI, "#E2F4EE"), (ys[1], "relearn $A$, or $B$", RELEARN, "#FBEADF"),
                       (ys[2], "no update: likelihood", INK, "#F7F7F7")):
        box(3.78, y, 1.24, h, s, ec=c, fc=f, color=c); arrow(3.52, 0.64, 3.75, y + h / 2); arrow(5.05, y + h / 2, 5.27, y + h / 2, c)
    for y, s, c in ((ys[0], "WikiText gap\n$A$ returns first?", WIKI), (ys[1], "relearning gap\n$A$ faster than $B$?", RELEARN),
                    (ys[2], "likelihood advantage\n$A$ more likely than $B$?", INK)):
        ax.text(5.32, y + h / 2, s, va="center", ha="left", color=c, fontsize=7.6, linespacing=1.15)
    save(fig, "fig_design")


NAMES = [("agn", "AG News"), ("dbp", "DBpedia"), ("qdbp", "DBpedia (Qwen)"), ("cpt", "Cont. pretraining"), ("fdbp", "DBpedia, full FT"),
         ("alp", "Alpaca"), ("falp", "Alpaca, full FT"), ("mbpp", "MBPP+ code")]
PARTIAL = [("dpo", "DPO"), ("gsm", "GSM8K"), ("qalp", "Alpaca (Qwen)")]
SWEEPS = [("Alp", "Alpaca, LoRA"), ("Fdbp", "DBpedia, full FT"), ("Dbp", "DBpedia, LoRA")]


def fig_main():
    """Figure 1: (a) every setting, one row each; (b) the three dose sweeps at the matched budget."""
    S = json.loads(NUM.read_text())
    fig = plt.figure(figsize=(FULL, 2.5))
    # (a) one row per setting: faint dots are seeds, large markers means. Partial settings: gain gaps, as in Table 1.
    ax = fig.add_axes([0.142, 0.145, 0.262, 0.70]); y, rows, groups = 0.0, [], {}
    for block, suf in ((NAMES, ""), (PARTIAL, "_gain")):
        prev = None
        for p, lab in block:
            typ = S[p]["type" + suf]
            if suf == "" and prev not in (None, typ):
                y -= 0.35
            w, r = np.array(S[p]["cf8" + suf]), np.array(S[p]["direct_peak" + suf])
            ax.plot([w.mean(), r.mean()], [y, y], color="#BDBDBD", lw=1.6, solid_capstyle="butt", zorder=1)
            for v, c, mk, ms in ((r, RELEARN, "s", 4.6), (w, WIKI, "o", 4.9)):
                ax.plot(v, np.full(len(v), y), mk, color=c, alpha=0.28, ms=2.3, mec="none", zorder=2)
                ax.plot(v.mean(), y, mk, color=c, ms=ms, mec="white", mew=0.5, zorder=3)
            rows.append((y, lab))
            if suf == "":
                groups.setdefault(typ, []).append(y)
            prev = typ; y -= 1
        if suf == "":
            line = y + 0.35; y -= 0.75
    ax.axhline(line, color="#BBBBBB", lw=0.6)
    ax.text(1.10, line - 0.12, "partial forgetting", ha="right", va="top", fontsize=7, style="italic", color="#555555")
    for typ, ys in groups.items():                                        # label of Section 2 beside its rows
        if len(ys) == 1:                                                  # one empty row: write the label inside it
            ax.text(1.10, ys[0], typ, ha="right", va="center", fontsize=7, color="#444444"); continue
        ax.plot([1.085, 1.085], [min(ys) - 0.32, max(ys) + 0.32], color="#888888", lw=0.8, clip_on=False)
        ax.text(1.115, np.mean(ys), typ.replace(" ", "\n"), ha="left", va="center",
                fontsize=7, linespacing=1.0, color="#444444")
    ax.set_yticks([a for a, _ in rows]); ax.set_yticklabels([l for _, l in rows]); ax.tick_params(axis="y", length=0)
    ax.set_ylim(rows[-1][0] - 0.6, 0.6); ax.set_xlim(-0.16, 1.1); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
    ax.spines["left"].set_visible(False); ax.axvline(0, color="#999999", lw=0.6, zorder=0)
    ax.grid(axis="x", color="#E9E9E9", lw=0.5); ax.set_axisbelow(True); ax.set_xlabel("taught $-$ withheld gap"); tag(ax, "a", x=-0.54)
    # (b) three dose sweeps at the matched budget; one step doubling has the same width in every panel --------
    cells = dose_cells(); means = {(d["method"], d["steps"]): d for d in S["_dose"]}; x0, unit_w = 0.552, 0.0322
    for j, (m, lab) in enumerate(SWEEPS):
        steps = sorted(s for mm, s in cells if mm == m and (mm, s) != ("Dbp", 3200))        # 3200: lost plasticity
        wid = unit_w * (np.log2(steps[-1] / steps[0]) + 0.8)
        ax = fig.add_axes([x0, 0.145, wid, 0.70]); x0 += wid + 0.018
        runs = [_dose_cell(*cells[(m, s)]) for s in steps]
        for key, c, mk in (("d32", RELEARN, "s"), ("cf32", WIKI, "o")):
            mu = np.array([np.mean([r[key] for r in q]) for q in runs])
            assert np.allclose(mu, [means[(m, s)][key] for s in steps]), (m, key)
            for i in range(5):                                             # the five seeds run at every dose (same order in each cell)
                ax.plot(steps, [q[i][key] for q in runs], color=c, lw=0.6, alpha=0.30, zorder=2)
            ax.plot(steps, mu, color=c, marker=mk, ms=4.4, lw=1.7, mec="white", mew=0.5, zorder=3)
        unit(ax, -0.06); ax.set_xscale("log", base=2); ax.set_xlim(steps[0] * 2 ** -0.4, steps[-1] * 2 ** 0.4); ax.minorticks_off()
        ax.set_xticks(steps); ax.set_xticklabels([str(s) for s in steps], fontsize=7)
        ax.text(0.5, 1.005, lab, transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
        if j:
            ax.set_yticklabels([]); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
        else:
            ax.set_ylabel("gap at $k{=}32$"); tag(ax, "b", x=-0.36)
        if j == 1:
            ax.set_xlabel("interference steps")
    fig.legend(handles=[Line2D([], [], color=WIKI, marker="o", ms=4.9, label="after WikiText restudy"), Line2D([], [], color=RELEARN, marker="s", ms=4.6, label="after relearning the facts")],
               loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, columnspacing=2.5, fontsize=8)
    save(fig, "fig_main")


def fig_predictor():
    """Likelihood advantage before restudy against the WikiText gap, all settings and doses."""
    S = json.loads(NUM.read_text()); X = S["_cross_cell"]
    fig, ax = plt.subplots(figsize=(COL, 2.0)); fig.subplots_adjust(0.14, 0.175, 0.99, 0.97); n = nd = 0
    for d in S["_dose"]:
        if (d["method"], d["steps"]) in (("Alp", 800), ("Fdbp", 400), ("Dbp", 400), ("Dbp", 3200)):
            continue                                                                         # map settings; lost plasticity
        ax.plot(d["lp"], d["cf8"], "D", ms=3.4, color="#8A8A8A", mec="none", zorder=2); nd += 1
    for p, _ in NAMES + PARTIAL:
        a, b = np.array(S[p]["lp0"]), np.array(S[p]["cf8"]); n += 1
        ax.errorbar(a.mean(), b.mean(), xerr=a.std(ddof=1), yerr=b.std(ddof=1), color=WIKI, ecolor="#A5DCCB", marker="o", ms=4.6, lw=0, elinewidth=0.7,
                    mfc="white" if (p, _) in PARTIAL else WIKI, zorder=3)
    assert int(X["PredN"]) == n and int(X["PredNDose"]) == n + nd
    unit(ax); ax.set_xlim(-0.3, 4.8); ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xlabel("likelihood advantage before restudy (nats)"); ax.set_ylabel("WikiText gap, $k{=}8$")
    ax.legend(handles=[Line2D([], [], color=WIKI, marker="o", ms=4.6, ls="", label="near-zero access"), Line2D([], [], color=WIKI, marker="o", ms=4.6, mfc="white", ls="", label="partial forgetting"),
                       Line2D([], [], color="#8A8A8A", marker="D", ms=3.4, ls="", label="other doses")], loc="upper left", handletextpad=0.3, borderaxespad=0.2)
    save(fig, "fig_predictor")


def fig_randomized():
    base, pb = R / "realknow_llama3b_randomized/realknow_memory", R / "realknow_llama3b/realknow_memory"
    get = lambda d, br, seeds: np.stack([old.curve(old.load(d / f"llama-3.2-3b__realknow_{br}_seed{s}.json")) for s in seeds])
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=True); fig.subplots_adjust(0.115, 0.185, 0.995, 0.90, wspace=0.10)
    ax = axs[0]
    A, B = get(base, "acquired", old.RND_SEEDS), get(base, "novice", old.RND_SEEDS)
    mA, mB = band(ax, KS, A, TAUGHT, "o"), band(ax, KS, B, HELD, "s", "--")
    lk = old.load(R / "rebuttal_20261110/leakage.json")["two_set_seen_unseen"]; ku = [2, 4, 8, 16, 32]
    U = np.array([[lk[str(s)]["novice"][str(k)]["acc_unseen"] for k in ku] for s in old.RND_SEEDS])
    ax.plot(ku, U.mean(0), color=INK, ls=":", lw=1.2)
    ax.annotate("", (8, mB[2] + .03), (8, mA[2] - .03), arrowprops=dict(arrowstyle="<->", lw=0.7, color=INK, shrinkA=0, shrinkB=0))
    ax.text(9, 0.50, f"{mA[2] - mB[2]:.2f}", fontsize=7.5)
    ax.text(2, 0.80, "taught", color=TAUGHT, fontsize=7.5); ax.text(75, 0.50, "withheld", color=HELD, fontsize=7.5)
    ax.text(40, 0.055, "not yet shown", color=INK, fontsize=7, va="center")
    ax.set_ylabel("access"); tag(ax, "a")
    ax = axs[1]
    band(ax, KS, get(pb, "acquired", old.PRE_SEEDS), TAUGHT, "o"); band(ax, KS, get(pb, "novice", old.PRE_SEEDS), HELD, "s", "--")
    ax.text(2, 0.80, "base-correct", color=TAUGHT, fontsize=7.5); ax.text(50, 0.30, "base-\nincorrect", color=HELD, fontsize=7.5, linespacing=1); tag(ax, "b")
    for a in axs:
        unit(a); budget(a); a.set_xticks([2, 8, 32, 128]); a.set_xticklabels(["2", "8", "32", "128"])
    axs[1].tick_params(axis="y", length=0)
    save(fig, "fig_randomized")


def _dots(ax, x, v, color, marker="o"):
    v = np.asarray(v, float)
    ax.plot(x + np.linspace(-0.09, 0.09, len(v)), v, "o", color=color, alpha=0.35, ms=3, mec="none")
    ax.errorbar(x + 0.2, v.mean(), yerr=v.std(ddof=1), color=color, marker=marker, ms=4.5, lw=1)


def _semantic():
    from .realknow_figure import _load_semantic_runs, _stack_semantic
    sem = _load_semantic_runs(R / "semantic_holdout_llama3b/semantic_holdout")
    return {f: _stack_semantic(sem, f)[1] for f in ("acquired_direct", "withheld_direct", "acquired_after_C", "withheld_after_C")}


def fig_disjoint():
    base = R / "realknow_llama3b_interaction/realknow_interaction"
    runs = [old.load(base / f"llama-3.2-3b__realknow_interaction_seed{s}.json") for s in old.INT_SEEDS]
    get = lambda key: np.stack([[{r["k"]: r[key] for r in run["restudy"]}[k] for k in KS] for run in runs])
    D, J, Bd, Bj = get("acquired_direct"), get("acquired_disjoint"), get("novice_direct"), get("novice_disjoint")
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.95), gridspec_kw={"width_ratios": [1.25, 0.7, 1.25]})
    fig.subplots_adjust(0.065, 0.17, 0.995, 0.90, wspace=0.28)
    ax = axs[0]
    band(ax, KS, D, RELEARN, "s", label="$A$ after restudy of $A$"); band(ax, KS, J, CSET, "D", label="$A$ after restudy of $C$")
    band(ax, KS, Bj, HELD, "o", "--", label="$B$ after restudy of $C$")
    unit(ax); budget(ax); ax.set_ylabel("access"); ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.30)); tag(ax, "a")
    ax = axs[1]; i8 = KS.index(8)
    _dots(ax, 0, D[:, i8] - Bd[:, i8], RELEARN, "s"); _dots(ax, 1, J[:, i8] - Bj[:, i8], CSET, "D")
    unit(ax); ax.set_xlim(-0.4, 1.6); ax.set_xticks([0.05, 1.05]); ax.set_xticklabels(["$A$ / $B$", "$C$ only"]); ax.set_xlabel("restudied set"); ax.set_ylabel("gap at $k{=}8$"); tag(ax, "b")
    ax = axs[2]; s = _semantic()
    band(ax, KS, s["acquired_after_C"], TAUGHT, "o", label="taught"); band(ax, KS, s["withheld_after_C"], HELD, "o", "--", label="withheld")
    unit(ax); budget(ax); ax.set_ylabel("access, untrained wording"); ax.legend(loc="upper right"); tag(ax, "c")
    save(fig, "fig_disjoint")


def fig_wording():
    s = _semantic(); fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.0), sharey=True); fig.subplots_adjust(0.085, 0.17, 0.995, 0.90, wspace=0.08)
    for ax, (a, b), t in zip(axs, (("acquired_direct", "withheld_direct"), ("acquired_after_C", "withheld_after_C")), "ab"):
        for f, c, mk, ls, lab in ((a, TAUGHT, "o", "-", "taught"), (b, HELD, "o", "--", "withheld")):
            for row in s[f]:
                ax.plot(KS, row, color=c, alpha=0.22, lw=0.6, ls=ls)
            ax.plot(KS, s[f].mean(0), color=c, marker=mk, ls=ls, lw=1.7, label=lab)
        g = s[a][:, 2] - s[b][:, 2]
        ax.axvline(8, color="#999999", lw=0.6, ls=":"); ax.text(0.10, 1.03, f"gap at $k{{=}}8$: ${g.mean():.2f}\\pm{g.std(ddof=1):.2f}$", transform=ax.transAxes, va="bottom", fontsize=7.5)
        unit(ax); budget(ax); tag(ax, t)
    axs[0].set_ylabel("access, untrained wording"); axs[1].legend(loc="upper right"); axs[1].tick_params(axis="y", length=0)
    save(fig, "fig_wording")


def fig_rank():
    fig, ax = plt.subplots(figsize=(5.2, 1.85)); fig.subplots_adjust(0.08, 0.185, 0.58, 0.97)
    ranks = [1, 2, 4, 8, 16, "full"]; x = np.arange(len(ranks))
    for cell, arm, lab, c, ls, mk in (("dbp_lora", "wikitext", "WikiText, DBpedia", WIKI, "-", "o"), ("agn_lora", "wikitext", "WikiText, AG News", WIKI, "--", "^"),
                                      ("fdbp_full", "wikitext", "WikiText, DBpedia full FT ($k{=}32$)", WIKI, ":", "D"),
                                      ("alp_lora", "direct_A", "relearning, Alpaca ($k{=}32$)", RELEARN, "-", "s")):
        runs = [json.loads(f.read_text()) for f in sorted((R / "resub_review/repairrank").glob(f"{cell}_seed??.json"))]
        g = [np.mean([next(q["A"] - q["B"] for q in r["rows"] if q["arm"] == arm and q["rank"] == rk) for r in runs]) for rk in ranks]
        ax.plot(x, np.array(g) / g[-1], color=c, ls=ls, marker=mk, label=lab)
    ax.axhline(1, color="#999999", lw=0.6, ls=":"); unit(ax); ax.set_ylim(0, 1.1); ax.set_xticks(x); ax.set_xticklabels([str(r) for r in ranks])
    ax.set_xlabel("rank kept per weight matrix"); ax.set_ylabel("share of the full gap"); ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "fig_rank")


def fig_severity():
    sev = old.load(old.SEV)["severity"]; depths = ["100", "400", "800", "1200"]
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.8)); fig.subplots_adjust(0.065, 0.19, 0.995, 0.89, wspace=0.30)
    for i, d in enumerate(depths):
        z = [old.load(R / f"rebuttal_20261110/zerostep/interference{d}_seed{r['seed']}.json") for r in sev[d]]
        _dots(axs[0], i, [r["after_interference"] for r in sev[d]], TAUGHT)
        _dots(axs[1], i - 0.24, [r["budgets"]["8"]["direct"] for r in sev[d]], RELEARN, "s"); _dots(axs[1], i + 0.16, [r["budgets"]["8"]["disjoint"] for r in sev[d]], CSET, "D")
        _dots(axs[2], i, [q["A"]["gold_logprob_mean"] - q["B"]["gold_logprob_mean"] for q in z], INK)
    for ax, lab, t in zip(axs, ("access on $A$, $k{=}0$", "gap at $k{=}8$", "likelihood advantage (nats)"), "abc"):
        if t != "c":
            unit(ax)
        ax.set_xticks(np.arange(4) + 0.08); ax.set_xticklabels(depths); ax.set_xlabel("interference steps"); ax.set_ylabel(lab); tag(ax, t)
    axs[1].set_ylim(-0.12, 1.04); axs[2].set_ylim(0, None); axs[2].grid(axis="y", color="#E4E4E4", lw=0.5); axs[2].set_axisbelow(True)
    axs[1].legend(handles=[Line2D([], [], color=RELEARN, marker="s", ls="", label="restudy $A$ / $B$"), Line2D([], [], color=CSET, marker="D", ls="", label="restudy $C$")],
                  loc="lower left", handlelength=1, borderaxespad=0.2)
    save(fig, "fig_severity")


def fig_uncertainty():
    from .uncertainty_figure import load_rows
    rows = load_rows(Path("paper_iclr2027/figures/fig_realknow_counterfactual.statistics.json"))
    labels = ["Pretrained knowledge", "Two-set, restudy $A$ / $B$", "Three-set, restudy $A$ / $B$", "Three-set, restudy $C$", "Untrained wording, restudy $C$", "Interaction: $A$ / $B$ minus $C$"]
    fig, ax = plt.subplots(figsize=(4.6, 1.75)); fig.subplots_adjust(0.335, 0.20, 0.84, 0.97)
    ys = [5.2, 4.2, 3.2, 2.2, 1.2, -0.1]; sty = {"observational": (TAUGHT, "o"), "randomized": (TAUGHT, "s"), "interaction": (HELD, "D")}
    for y, r in zip(ys, rows):
        c, mk = sty[r["kind"]]
        ax.errorbar(r["mean"], y, xerr=r["sd"], color=c, marker=mk, ms=4.2, lw=1, mfc="white" if r["kind"] == "observational" else c)
        ax.text(1.04, y, f"${r['mean'] + 1e-10:.2f}\\pm{r['sd'] + 1e-10:.2f}$", transform=ax.get_yaxis_transform(), va="center", fontsize=7.5)
    ax.axvline(0, color="#777777", lw=0.6, ls="--"); ax.axhline(0.55, color="#BBBBBB", lw=0.6)
    ax.set_yticks(ys); ax.set_yticklabels(labels); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.25, 1.0); ax.set_ylim(-0.7, 5.7); ax.set_xlabel("gap at $k{=}8$")
    save(fig, "fig_uncertainty")


def fig_codebook():
    from .codebook_savings import _arm_savings, _load_arm
    rows = _arm_savings(_load_arm(str(R / "codebook_llama3b_sharp"), "codebook_memory"), "codebook"); assert {r["seed"] for r in rows} == {1, 2, 42}
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.75), gridspec_kw={"width_ratios": [0.8, 1.3, 0.9]}); fig.subplots_adjust(0.065, 0.20, 0.995, 0.89, wspace=0.32)
    ax = axs[0]
    _dots(ax, 0, [r["code_drop_acq"] for r in rows], TAUGHT); _dots(ax, 1, [r["acq_reach16"] or 0 for r in rows], INK)
    unit(ax); ax.set_xlim(-0.4, 1.6); ax.set_xticks([0.05, 1.05]); ax.set_xticklabels(["greedy\nrecall lost", "best-of-16\nafterwards"]); ax.set_ylabel("fraction"); tag(ax, "a")
    ax = axs[1]
    for key, c, mk, ls, lab in (("restudy_acq", TAUGHT, "o", "-", "taught"), ("restudy_nov", HELD, "o", "--", "withheld")):
        ks = [k for k, _ in rows[0][key]]; Y = np.array([[dict(r[key])[k] for k in ks] for r in rows])
        for q in Y:
            ax.plot(ks, q, color=c, alpha=0.25, lw=0.6, ls=ls)
        ax.plot(ks, Y.mean(0), color=c, marker=mk, ls=ls, label=lab)
    unit(ax); budget(ax, ks); ax.set_xlabel("restudy examples $k$"); ax.set_ylabel("recall"); ax.legend(loc="lower right"); tag(ax, "b")
    ax = axs[2]
    for y, r in enumerate(rows):
        ca, cn = (next(k for k, v in r[key] if v >= r["tau"]) for key in ("restudy_acq", "restudy_nov"))
        ax.plot([ca, cn], [y, y], color="#C8C8C8", lw=1); ax.plot(ca, y, "o", color=TAUGHT, ms=4.5); ax.plot(cn, y, "o", color=HELD, ms=4.5)
        ax.text(ca, y + .16, str(ca), ha="center", fontsize=7.5); ax.text(cn, y + .16, str(cn), ha="center", fontsize=7.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"seed {r['seed']}" for r in rows]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 74); ax.set_xticks([0, 20, 40, 60]); ax.set_ylim(-0.4, len(rows) - 0.4); ax.set_xlabel("examples to criterion"); tag(ax, "c")
    save(fig, "fig_codebook")


FIGS = {f[4:]: g for f, g in list(globals().items()) if f.startswith("fig_")}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*", choices=list(FIGS)); a = ap.parse_args()
    style()
    for n in a.only or FIGS:
        FIGS[n]()
