"""Collate result JSONs and render the proposal's predicted figures/tables.

    python -m recoverable_forgetting.analysis.figures \
        --results results/recoverable_forgetting \
        --mechanism results/mechanism \
        --out figures/

Produces:
  * fig1_decomposition.png  -- stacked permanent/soft bars per method (Fig. 1)
  * fig2_pf_curve.png       -- PF(N) vs decode budget per method        (Fig. 2)
  * fig3_mechanism.png      -- SFT vs GRPO forgetting + master-eq scatter(Fig. 3)
  * summary.csv / summary.md-- the headline table (raw drop, PF, rho, ...)

Averages over seeds; missing cells are skipped gracefully.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from statistics import mean
from typing import Dict, List
from pathlib import Path


def save_paper_figure(fig, path, *, height=3.0):
    """Static ICLR export contract: 5.5-inch text width; vector + 300-dpi PNG.

    Preserve the source observations and plot families. Use readable final-size
    type, descriptive titles, quiet grids and non-color distinctions. Inspect
    the exported PDF in the manuscript, not just the standalone canvas.
    """
    from matplotlib.text import Text
    fig.set_size_inches(5.5, height)
    for artist in fig.findobj(match=Text):
        artist.set_fontsize(7)
    for ax in fig.axes:
        ax.title.set_fontsize(8)
        ax.xaxis.label.set_fontsize(7.5)
        ax.yaxis.label.set_fontsize(7.5)
    if fig._suptitle is not None:
        fig._suptitle.set_fontsize(8.5)
    fig.tight_layout(pad=.6, w_pad=1.2, h_pad=1.5)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")

def apply_style():
    """Consistent publication styling across every figure (call once, in main)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
        "legend.frameon": False, "lines.linewidth": 2.0, "figure.autolayout": True,
    })


# headline order matches the proposal's predicted-pattern table
METHOD_ORDER = ["sft", "sft_smooth", "grpo", "grpo_kl", "replay"]
METHOD_LABEL = {
    "sft": "SFT (hard)", "sft_smooth": "SFT+smooth", "grpo": "GRPO",
    "grpo_kl": "GRPO+KL", "replay": "replay",
}


def load_results(results_dir: str, path_filter: str | None = None) -> Dict[str, List[dict]]:
    """Group result JSONs by method (averaging over seeds happens later).

    ``path_filter`` (a substring of the file path, e.g. "cls_heavy/qwen3-4b")
    restricts to ONE clean experiment so bars are not pooled across tasks/regimes.
    """
    by_method: Dict[str, List[dict]] = defaultdict(list)
    for path in glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True):
        if path_filter and path_filter not in path:
            continue
        if "/predict/" in path:   # predictor JSONs have no decomposition; skip here
            continue
        try:
            d = json.loads(open(path).read())
            if "budgets" not in d:
                continue
            method = d.get("config", {}).get("method") or _method_from_name(path)
            by_method[method].append(d)
        except Exception as e:  # pragma: no cover - defensive
            print(f"  skip {path}: {e}")
    return by_method


def _method_from_name(path: str) -> str:
    base = os.path.basename(path)
    # longest first: "_sft_" is a substring of "_sft_smooth_" -- checking in
    # METHOD_ORDER order misclassified every sft_smooth file as sft.
    for m in sorted(METHOD_ORDER, key=len, reverse=True):
        if f"_{m}_" in base:
            return m
    return "unknown"


def _headline(d: dict, budget=1, mode="global") -> dict:
    budgets = d.get("budgets", {})
    if not isinstance(budgets, dict):   # new-schema JSONs (realknow/codebook/pareto): skip
        budgets = {}
    key = str(budget) if str(budget) in budgets else (budget if budget in budgets else None)
    if key is None and budgets:
        key = sorted(budgets, key=lambda k: int(k))[0]
    agg = budgets.get(key, {}).get(mode, {}) if key is not None else {}
    return {
        "total": agg.get("total_forgetting", float("nan")),
        "pf": agg.get("permanent_forgetting_rate", float("nan")),
        "soft": agg.get("soft_forgetting", float("nan")),
        "rho": agg.get("rho", float("nan")),
        "support_pf": d.get("support_pf", float("nan")),
    }


def summarise(by_method) -> List[dict]:
    rows = []
    for m in METHOD_ORDER + [k for k in by_method if k not in METHOD_ORDER]:
        runs = by_method.get(m, [])
        if not runs:
            continue
        hs = [_headline(d) for d in runs]
        agg = lambda k: mean([h[k] for h in hs if h[k] == h[k]]) if any(
            h[k] == h[k] for h in hs) else float("nan")
        rows.append({
            "method": m, "n_seeds": len(runs),
            "raw_drop": agg("total"), "PF": agg("pf"),
            "soft": agg("soft"), "rho": agg("rho"),
            "support_PF": agg("support_pf"),
        })
    return rows


def write_summary(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cols = ["method", "n_seeds", "raw_drop", "PF", "soft", "rho", "support_PF"]
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(
                (METHOD_LABEL.get(r[c], r[c]) if c == "method"
                 else (f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c])))
                for c in cols) + " |\n")
    print(f"  wrote summary.csv / summary.md ({len(rows)} methods)")


# ---- figures (matplotlib optional) ---------------------------------------
def _split_at(by_method, budget):
    """Per-method (permanent, soft) at a given decode budget (pooled over seeds)."""
    methods, perm, soft = [], [], []
    for m in METHOD_ORDER:
        runs = by_method.get(m, [])
        ps, ss = [], []
        for d in runs:
            b = d.get("budgets", {})
            if not isinstance(b, dict):   # new-schema JSONs: skip
                continue
            key = str(budget) if str(budget) in b else (budget if budget in b else None)
            agg = b.get(key, {}).get("global", {}) if key is not None else {}
            if agg:
                ps.append(agg.get("permanent_forgetting_rate", float("nan")))
                ss.append(agg.get("soft_forgetting", float("nan")))
        if ps:
            methods.append(m); perm.append(mean(ps)); soft.append(mean(ss))
    return methods, perm, soft


def fig1_decomposition(by_method, out_dir):
    """Greedy (N=1) vs sampling (large N): at greedy, temperature can't help so the
    drop looks all-permanent; under sampling, most of it is soft/recoverable."""
    plt = _plt()
    if plt is None:
        return
    # pick the largest budget present as the "sampling" panel
    budgets = set()
    for runs in by_method.values():
        for d in runs:
            budgets.update(int(k) for k in d.get("budgets", {}))
    if not budgets:
        return
    hi = max(budgets)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, N, title in [(axes[0], 1, "(a) One draw ($N=1$)"),
                         (axes[1], hi, f"(b) Analytical best-of-{hi:,}")]:
        methods, perm, soft = _split_at(by_method, N)
        soft = [max(s, 0.0) for s in soft]
        x = range(len(methods))
        ax.bar(x, perm, label="residual after re-tempering", color="#454b54")
        ax.bar(x, soft, bottom=perm, label="recovered by re-tempering",
               color="#b9cee8", hatch="//")
        ax.set_xticks(list(x))
        ax.set_xticklabels([METHOD_LABEL.get(m, m) for m in methods], rotation=20)
        ax.set_title(title)
    axes[0].set_ylabel("accuracy drop (probe)")
    axes[1].legend(loc="upper right")
    fig.suptitle("Probability-based decomposition under two budgets")
    fig.tight_layout()
    p = os.path.join(out_dir, "fig1_decomposition.png")
    save_paper_figure(fig, p)
    print(f"  wrote {p}")


def fig2_pf_curve(by_method, out_dir):
    plt = _plt()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in METHOD_ORDER:
        runs = by_method.get(m, [])
        if not runs:
            continue
        curves = [d.get("pf_curve", {}).get("global") for d in runs]
        curves = [c for c in curves if c and c.get("budgets")]
        if not curves:
            continue
        # runs may use different budget grids; average only the most common grid
        from collections import Counter
        budgets = Counter(tuple(c["budgets"]) for c in curves).most_common(1)[0][0]
        same = [c for c in curves if tuple(c["budgets"]) == budgets]
        pf = [mean([c["pf"][i] for c in same if c["pf"][i] == c["pf"][i]])
              for i in range(len(budgets))]
        ax.plot(list(budgets), pf, marker="o", label=METHOD_LABEL.get(m, m))
    ax.set_xscale("log")
    ax.set_xlabel("decode budget N")
    ax.set_ylabel("permanent forgetting PF(N)")
    ax.set_title("Fig 2 — PF(N) vs decode budget")
    ax.legend()
    fig.tight_layout()
    p = os.path.join(out_dir, "fig2_pf_curve.png")
    fig.savefig(p, dpi=150)
    print(f"  wrote {p}")


def fig_forget_at_k(by_method, out_dir):
    """Forget@k: rank-based, temperature-invariant permanent-forgetting curve."""
    plt = _plt()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    plotted = False
    for m in METHOD_ORDER:
        runs = [d for d in by_method.get(m, []) if d.get("forget_at_k")]
        if not runs:
            continue
        ks = runs[0]["forget_at_k"]["ks"]
        curves = [r["forget_at_k"]["forget_at_k"] for r in runs
                  if r["forget_at_k"]["ks"] == ks]
        fk = [mean([c[i] for c in curves]) for i in range(len(ks))]
        ax.plot(ks, fk, marker="s", label=METHOD_LABEL.get(m, m))
        plotted = True
    if not plotted:
        return
    ax.set_xscale("log")
    ax.set_xlabel("decode budget k (top-k reach)")
    ax.set_ylabel("Forget@k  (permanent, T-invariant)")
    ax.set_title("Forget@k — rank-based permanent forgetting vs budget")
    ax.legend()
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_forget_at_k.png")
    fig.savefig(p, dpi=150)
    print(f"  wrote {p}")


def _wilson(p, n, z=1.96):
    """Wilson 95% interval for a binomial rate."""
    if not n:
        return (0.0, 1.0)
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    hw = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (max(0.0, ctr - hw), min(1.0, ctr + hw))


def _required_N(reach, target, Ns):
    """Smallest budget with reach >= target, log-N interpolated on the grid;
    None if never reached."""
    import math
    prev_N, prev_r = None, None
    for N in Ns:
        r = reach[N]
        if r >= target:
            if prev_N is None or r <= prev_r:
                return float(N)
            f = (target - prev_r) / max(r - prev_r, 1e-12)
            return math.exp(math.log(prev_N) + f * (math.log(N) - math.log(prev_N)))
        prev_N, prev_r = N, r
    return None


def fig_recovery(results_dir, out_dir):
    """Paper figure: (a) unrecovered forgetting vs budget with the measured
    region drawn solid and the geometric extrapolation dashed, seed bands /
    Wilson CIs; (b) the inference cost to retrieve — budget needed to recover
    50% / 90% of the finally-reachable forgotten mass, plus the floor at the
    measured budget with a binomial CI.  Headline cells (extk + fmttest)."""
    plt = _plt()
    if plt is None:
        return
    import numpy as np
    cells = {}   # (model, method) -> list of recovery_suite dicts (one per seed)
    seen = set()  # (model, method, seed): dedupe across recipe dirs, fmttest first
    for sub in ("fmttest", "extk", "extk_fix"):
        for p in glob.glob(os.path.join(results_dir, sub, "*", "*.json")):
            try:
                d = json.loads(open(p).read())
            except Exception:
                continue
            rs = d.get("recovery_suite")
            cfg = d.get("config", {})
            if not rs or cfg.get("method") not in ("sft", "grpo"):
                continue
            # exclude cells whose training failed: their "eviction" is the
            # never-learned artifact, not forgetting
            if (d.get("new_task_acc") or 0) < 0.5:
                continue
            model = cfg.get("model_name", "?").split("/")[-1].lower()
            if model not in ("qwen3-4b", "llama-3.2-3b"):
                continue
            key = (model, cfg["method"], cfg.get("seed"))
            if key in seen:
                continue
            seen.add(key)
            cells.setdefault((model, cfg["method"]), []).append(rs)
    if not cells:
        print("  (no headline recovery_suite results; skipping)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    styles = {"qwen3-4b": "o", "llama-3.2-3b": "s"}
    meas_cut = {}
    for (model, method), rss in sorted(cells.items()):
        col = _C_BLUE if method == "sft" else _C_YELLOW
        grids = [set(int(k) for k in rs["reach_curve"]) for rs in rss]
        Ns = sorted(set.intersection(*grids))           # seeds may differ in K
        K = min(int(rs.get("n_samples_per_temp", 96)) for rs in rss)
        curves = np.array([[1 - rs["reach_curve"][str(N)] for N in Ns] for rs in rss])
        mean = curves.mean(0)
        meas = [N <= K for N in Ns]
        mNs = [N for N, m in zip(Ns, meas) if m] + [K]
        mVs = list(mean[: sum(meas)]) + [float(np.interp(np.log(K), np.log(Ns), mean))]
        xNs = [K] + [N for N, m in zip(Ns, meas) if not m]
        xVs = [mVs[-1]] + list(mean[sum(meas):])
        short = "Qwen 4B" if model == "qwen3-4b" else "Llama 3B"
        lbl = f"{short}, {method.upper()} (n={len(rss)})"
        axes[0].plot(mNs, mVs, marker=styles.get(model, "o"), color=col, label=lbl)
        axes[0].plot(xNs, xVs, linestyle="--", marker=styles.get(model, "o"),
                     markerfacecolor="white", color=col)
        if len(rss) > 1:                                 # seed band
            axes[0].fill_between(Ns, curves.min(0), curves.max(0), color=col, alpha=0.15)
        else:                                            # Wilson CI at measured pts
            n = rss[0].get("n_probes", 0)
            los, his = zip(*[_wilson(v, n) for v in mean])
            axes[0].fill_between(Ns, los, his, color=col, alpha=0.12)
        meas_cut[(model, method)] = K
    K0 = max(meas_cut.values())
    axes[0].axvline(K0, color="#9b9a97", lw=0.8)
    axes[0].text(K0 * 1.3, axes[0].get_ylim()[1] * 0.92, "measured | extrapolated",
                 fontsize=8, color="#9b9a97")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("sampling budget $N$ (best temperature)")
    axes[0].set_ylabel("unrecovered fraction (1 − reach@N)")
    axes[0].set_title("(a) Recovery across sampling budgets")
    axes[0].legend(fontsize=8, loc="center right", bbox_to_anchor=(1, .46))

    # (b) inference cost to retrieve the still-reachable forgotten knowledge
    order = [k for k in [("qwen3-4b", "sft"), ("qwen3-4b", "grpo"),
                         ("llama-3.2-3b", "sft"), ("llama-3.2-3b", "grpo")] if k in cells]
    width = 0.38
    for j, target in enumerate((0.5, 0.9)):
        vals, extrap = [], []
        for key in order:
            rss = cells[key]
            K = meas_cut[key]
            per = []
            for rs in rss:
                rc = {int(k): v for k, v in rs["reach_curve"].items()}
                Ns = sorted(rc)
                top = rc[max(Ns)]
                per.append(_required_N(rc, target * top, Ns) if top > 0 else None)
            per = [v for v in per if v is not None]
            v = float(np.mean(per)) if per else np.nan
            vals.append(v)
            extrap.append(v > K if np.isfinite(v) else False)
        x = np.arange(len(order)) + (j - 0.5) * width
        cols = [_C_BLUE if m == "sft" else _C_YELLOW for _, m in order]
        bars = axes[1].bar(x, vals, width, color=cols,
                           alpha=1.0 if target == 0.5 else 0.55,
                           hatch=None, edgecolor="white")
        for b, ex in zip(bars, extrap):
            if ex:
                b.set_hatch("//")
        for xi, v in zip(x, vals):
            if np.isfinite(v):
                axes[1].text(xi, v * 1.15, f"{v:.0f}", ha="center", fontsize=8)
    axes[1].set_yscale("log")
    axes[1].set_xticks(range(len(order)))
    axes[1].set_xticklabels([f"{'Qwen 4B' if m == 'qwen3-4b' else 'Llama 3B'}\n{meth.upper()}\n{np.mean([r['evicted_fraction'] for r in cells[(m, meth)]]):.2f}"
                             for m, meth in order], fontsize=8)
    axes[1].set_xlabel("model / method / measured floor")
    axes[1].set_ylabel("samples needed per probe (log)")
    axes[1].set_title("(b) Retrieval cost\n50% (dark) / 90% (light)")
    fig.tight_layout()
    pth = os.path.join(out_dir, "fig_recovery.png")
    save_paper_figure(fig, pth); print(f"  wrote {pth}")


def fig_continual(results_dir, out_dir):
    """Sequential-CL figures: per-run R-matrix heatmap (acc on task j after task i)
    + a bar of average accuracy / average forgetting / BWT per run."""
    plt = _plt()
    if plt is None:
        return
    import numpy as _np
    runs = []
    for p in sorted(glob.glob(os.path.join(results_dir, "continual", "*.json"))):
        try:
            d = json.loads(open(p).read())
            if "R" in d and "average_forgetting" in d:
                runs.append((os.path.basename(p), d))
        except Exception:
            pass
    if not runs:
        print("  (no continual results; skipping)")
        return
    # (a) one heatmap per run
    for name, d in runs:
        R = _np.array(d["R"], float)
        seq = [s.replace("trace_", "").replace("_", "")[:9] for s in d["sequence"]]
        fig, ax = plt.subplots(figsize=(1.2 * len(seq) + 2, 1.0 * len(seq) + 1.5))
        im = ax.imshow(R, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(seq))); ax.set_xticklabels(seq, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(len(seq))); ax.set_yticklabels(seq, fontsize=8)
        ax.set_xlabel("evaluated task"); ax.set_ylabel("after training task")
        for i in range(len(seq)):
            for j in range(len(seq)):
                if not _np.isnan(R[i, j]):
                    ax.text(j, i, f"{R[i,j]*100:.0f}%", ha="center", va="center",
                            color="white" if R[i, j] < 0.6 else "black", fontsize=7)
        m = d["config"].get("method", "?")
        ax.set_title(f"R-matrix ({m}): acc(task j | after task i)\n"
                     f"avg_acc={d['average_accuracy']*100:.0f}%  "
                     f"avg_forget={d['average_forgetting']*100:.0f}%  BWT={d['bwt']*100:+.0f}%")
        cb = fig.colorbar(im, fraction=0.046, pad=0.04, ticks=[0, 0.25, 0.5, 0.75, 1.0])
        cb.ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        fig.tight_layout()
        # collision-free compact tag: keep model + method + seed (the [:40]
        # truncation used to drop them, so seeds/methods overwrote each other)
        stem = name.replace(".json", "")
        base, method, seed = stem.rsplit("_", 2)
        model, seq = (base.split("_", 1) + [""])[:2]
        tag = f"{model}_{seq[:12]}-{seq.count('-') + 1}t_{method}_{seed}"
        sub = os.path.join(out_dir, "trace") if "trace" in tag else out_dir
        os.makedirs(sub, exist_ok=True)
        pth = os.path.join(sub, f"fig_Rmatrix_{tag}.png")
        fig.savefig(pth, dpi=150); print(f"  wrote {pth}")
    # (b) summary bars across runs
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(runs)), 4.2))
    labels = [d["config"].get("method", "?") + "\n" +
              ("TRACE" if "trace" in n else "cls") for n, d in runs]
    x = _np.arange(len(runs)); w = 0.35
    accs = [d["average_accuracy"]*100 for _, d in runs]
    fgts = [d["average_forgetting"]*100 for _, d in runs]
    b1 = ax.bar(x - w/2, accs, w, label="avg accuracy", color="#2a9d8f")
    b2 = ax.bar(x + w/2, fgts, w, label="avg forgetting", color="#d90429")
    ax.bar_label(b1, fmt="%.0f%%", fontsize=8); ax.bar_label(b2, fmt="%.0f%%", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("%"); ax.axhline(0, color="gray", lw=0.6); ax.legend()
    ax.set_title("Continual learning: average accuracy & forgetting per run")
    fig.tight_layout()
    os.makedirs(os.path.join(out_dir, "trace"), exist_ok=True)
    pth = os.path.join(out_dir, "trace", "fig_continual_summary.png")
    fig.savefig(pth, dpi=150); print(f"  wrote {pth}")


def fig_protocol_confound(results_dir, out_dir):
    """Forgetting under an increasingly powerful ELICITATION ladder
    (greedy -> best-of-N sampling -> +few-shot -> +re-instruction -> all ops).
    Rankings across models reorder with the protocol and converge only at the
    operator-invariant true floor -- so few-shot/ICL comparisons are confounded
    the same way single-decoder comparisons are."""
    plt = _plt()
    if plt is None:
        return
    runs = {}  # model -> recovery_suite (SFT only; one per model)
    for p in glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True):
        try:
            d = json.loads(open(p).read())
            if d.get("config", {}).get("method") != "sft":
                continue
            rs = d.get("recovery_suite", {})
            if rs.get("prompt_ops"):
                runs[d["config"]["model_name"].split("/")[-1]] = rs
        except Exception:
            pass
    if len(runs) < 2:
        print("  (need >=2 models with prompt_ops for fig_protocol_confound; skipping)")
        return
    stages = ["greedy", "best-of-N", "+few-shot", "+re-instruct", "all ops\n(true floor)"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for mdl in sorted(runs):
        rs = runs[mdl]; rc = rs["reach_curve"]; po = rs["prompt_ops"]
        E = rs["evicted_fraction"]
        greedy = 1 - (rc.get("1", rc.get(1, 0)))
        y = [greedy, E, E * (1 - po["fewshot_recovers_of_evicted"]),
             E * (1 - po["reinstruct_recovers_of_evicted"]), po["evicted_fraction_all_ops"]]
        ax.plot(range(len(stages)), y, marker="o", label=mdl)
    ax.set_xticks(range(len(stages))); ax.set_xticklabels(stages)
    ax.set_ylabel("unrecovered forgetting")
    ax.set_title("Forgetting vs elicitation protocol (SFT)\n"
                 "rankings reorder across protocols; converge only at the true floor")
    ax.legend(fontsize=8)
    fig.tight_layout()
    pth = os.path.join(out_dir, "fig_protocol_confound.png")
    fig.savefig(pth, dpi=150); print(f"  wrote {pth}")


def fig_plasticity(results_dir, out_dir, model_filter=None):
    """New-task accuracy per method (did each method learn the task?). Bars with
    seed error bars. Distinguishes 'learned the task' from 'low loss' — e.g.
    label smoothing keeps loss high yet still learns."""
    plt = _plt()
    if plt is None:
        return
    import numpy as _np
    acc = {}  # method -> {seed: new_task_acc}
    for p in glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True):
        try:
            d = json.loads(open(p).read())
            nta = d.get("new_task_acc")
            cfg = d.get("config", {})
            if nta is None:
                continue
            if model_filter and model_filter not in cfg.get("model_name", ""):
                continue
            acc.setdefault(cfg.get("method", "?"), {})[cfg.get("seed")] = nta
        except Exception:
            pass
    if not acc:
        print("  (no new_task_acc found; skipping fig_plasticity)")
        return
    order = [m for m in METHOD_ORDER if m in acc] + [m for m in acc if m not in METHOD_ORDER]
    means = [float(_np.mean(list(acc[m].values()))) for m in order]
    errs = [float(_np.std(list(acc[m].values()))) for m in order]
    cols = {"sft": "#d90429", "sft_smooth": "#f48c06", "grpo": "#0077b6", "grpo_kl": "#48cae4"}
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.bar(range(len(order)), means, yerr=errs, capsize=4,
           color=[cols.get(m, "#888") for m in order])
    for i, m in enumerate(order):
        ax.text(i, means[i] + 0.01, f"{means[i]:.2f}\n(n={len(acc[m])})", ha="center", fontsize=8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([METHOD_LABEL.get(m, m) for m in order], rotation=15)
    ax.set_ylabel("new-task accuracy"); ax.set_ylim(0, 1.05)
    ax.axhline(1.0, ls="--", color="gray", lw=0.6)
    title = "New-task accuracy (plasticity)" + (f" — {model_filter}" if model_filter else "")
    ax.set_title(title + "\n(did each method learn the task?)")
    fig.tight_layout()
    pth = os.path.join(out_dir, "fig_plasticity.png")
    fig.savefig(pth, dpi=150); print(f"  wrote {pth}")


def fig_confound(results_dir, out_dir):
    """THE motivating figure: apparent forgetting depends on the decoder, so
    cross-method 'forgets less' claims are confounded. Per method, apparent
    forgetting (1 − reach) vs sampling budget N and vs temperature; rankings
    move with the decoder, and only the N→∞ residual is a fair comparison."""
    plt = _plt()
    if plt is None:
        return
    import numpy as np
    runs = {}; models = set()
    for p in glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True):
        try:
            d = json.loads(open(p).read())
            rs = d.get("recovery_suite")
            if rs:
                cfg = d["config"]
                models.add(cfg.get("model_name", "?"))
                runs.setdefault((cfg.get("model_name", "?"), cfg["method"]), []).append(rs)
        except Exception:
            pass
    if len(runs) < 2:
        print("  (need >=2 methods with recovery_suite for fig_confound; skipping)")
        return
    if len(models) > 1:
        # one model per confound panel — avoid silently mixing families
        print(f"  (fig_confound: {len(models)} models present; point --results at one "
              f"model subdir for a clean per-model figure. Skipping.)")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    cmap = {"sft": "#2864b7", "sft_smooth": "#858b94", "grpo": "#c77826", "grpo_kl": "#454b54"}
    markers = {"sft": "o", "sft_smooth": "s", "grpo": "^", "grpo_kl": "D"}
    for (mdl, m) in sorted(runs, key=lambda x: x[1]):
        rss = runs[(mdl, m)]; col = cmap[m]; mk = markers[m]
        Ns = np.array(sorted(set.intersection(*[set(map(int, r["reach_curve"])) for r in rss])))
        K = min(int(r["n_samples_per_temp"]) for r in rss)
        curves = np.array([[1-r["reach_curve"][str(n)] for n in Ns] for r in rss])
        ys = curves.mean(0)
        for mask, ls in ((Ns <= K, "-"), (Ns >= max(Ns[Ns <= K]), "--")):
            axes[0].plot(Ns[mask], ys[mask], marker=mk, ms=3, ls=ls, color=col,
                         label=f"{METHOD_LABEL.get(m,m)} (n={len(rss)})" if ls == "-" else None)
        axes[0].fill_between(Ns, curves.min(0), curves.max(0), color=col, alpha=.10)
        pts = [r.get("per_temp_reach", {}) for r in rss]
        if all(pts):
            ts = sorted(set.intersection(*[set(p) for p in pts]), key=float)
            vals = np.array([[1-p[t] for t in ts] for p in pts])
            axes[1].plot(list(map(float, ts)), vals.mean(0), marker=mk, ms=3,
                         label=METHOD_LABEL.get(m,m), color=col)
    axes[0].set_xscale("log"); axes[0].set_xlabel("sampling budget N (best-of-N)")
    axes[0].set_ylabel("apparent forgetting (1 − reach)")
    axes[0].set_title("(a) Sampling budget\nsolid: measured; dashed: extrapolated")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("temperature T"); axes[1].set_ylabel("apparent forgetting (1 − reach@K)")
    axes[1].set_title("(b) Sampling temperature")
    fig.suptitle("Decoder-dependent recovery on Qwen3-4B")
    fig.tight_layout()
    pth = os.path.join(out_dir, "fig_confound.png")
    save_paper_figure(fig, pth); print(f"  wrote {pth}")


def fig_scaling(scaling_dir, out_dir):
    """Validate Forget@k vs (scale, sampling budget k, temperature)."""
    plt = _plt()
    if plt is None:
        return
    runs = []
    for p in glob.glob(os.path.join(scaling_dir, "**", "*.json"), recursive=True):
        try:
            d = json.loads(open(p).read())
            rs = d.get("recovery_suite")
            runs.append({
                "params": d.get("param_count", 0),
                "method": d.get("config", {}).get("method", "?"),
                "model": d.get("config", {}).get("model_name", "?").split("/")[-1],
                "fk": d.get("forget_at_k"),
                "ts": d.get("temperature_sweep"),
                # rigorous eviction floor (survives N->1e6) when available;
                # else fall back to the rank-based permanent_eviction
                "evicted": rs.get("evicted_fraction") if rs else None,
            })
        except Exception:
            pass
    runs = [r for r in runs if r["params"] and r["fk"]]
    if not runs:
        print("  (no scaling results; skipping)")
        return

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))

    # (1) scaling law: eviction floor vs params, per method. Prefer the rigorous
    # recovery-suite evicted_fraction (survives N->1e6); average over seeds.
    import numpy as _np
    def _floor(r):
        return r["evicted"] if r["evicted"] is not None else (
            r["fk"].get("permanent_eviction", float("nan")) if r["fk"] else float("nan"))
    # plot one line per (model-family, method) so families are not mixed on the
    # scaling axis (e.g. Llama-3.2-3B must not sit on the Qwen3 curve).
    fam = lambda m: m.split("-")[0]
    for method in ("sft", "grpo"):
        for family in sorted({fam(r["model"]) for r in runs if r["method"] == method}):
            by_p = {}
            for r in runs:
                if r["method"] == method and fam(r["model"]) == family and r["params"]:
                    by_p.setdefault(r["params"], []).append(_floor(r))
            pts = sorted((p, _np.nanmean(v), _np.nanstd(v)) for p, v in by_p.items())
            if pts:
                xs, ys, es = zip(*pts)
                ax[0].errorbar(xs, ys, yerr=es, marker="o", capsize=3,
                               label=f"{family} {method}")
    ax[0].set_xscale("log"); ax[0].set_xlabel("parameters")
    ax[0].set_ylabel("eviction floor (survives N→∞)")
    ax[0].set_title("Forgetting vs scale (rigorous metric, ±seed std)"); ax[0].legend(fontsize=8)

    # (2) sampling effect: Forget@k vs k, one line per scale (SFT)
    for r in sorted([r for r in runs if r["method"] == "sft"], key=lambda r: r["params"]):
        ks = r["fk"]["ks"]; fk = r["fk"]["forget_at_k"]
        ax[1].plot(ks, fk, marker=".", label=r["model"])
    ax[1].set_xscale("log"); ax[1].set_xlabel("decode budget k (top-k reach)")
    ax[1].set_ylabel("Forget@k (SFT)"); ax[1].set_title("Effect of sampling x scale")
    ax[1].legend(fontsize=8)

    # (3) temperature effect: acc_ft vs T per scale (SFT); soft recovery
    for r in sorted([r for r in runs if r["method"] == "sft" and r["ts"]],
                    key=lambda r: r["params"]):
        ts = r["ts"]; ax[2].plot(ts["temps"], ts["acc_ft"], marker=".", label=r["model"])
    ax[2].set_xlabel("temperature T"); ax[2].set_ylabel("probe accuracy (ft)")
    ax[2].set_title("Effect of temperature (soft recovery)"); ax[2].legend(fontsize=8)

    fig.tight_layout()
    p = os.path.join(out_dir, "fig_scaling.png")
    fig.savefig(p, dpi=150)
    print(f"  wrote {p}")


def _best_predict_run(results_dir):
    """Pick the real-LLM predictor run with the strongest signal (for the scatter)."""
    best = None
    for p in glob.glob(os.path.join(results_dir, "**", "predict", "**", "*.json"),
                       recursive=True):
        try:
            d = json.loads(open(p).read())
            c = d.get("correlations", {})
            pp = d.get("per_probe", [])
            sp = c.get("spearman", float("nan"))
            if pp and sp == sp:  # not NaN
                cfg = d.get("config", {})
                score = abs(sp) * min(len(pp), 600)  # prefer strong + large-n
                if best is None or score > best[0]:
                    best = (score, d, cfg.get("model_name", "?").split("/")[-1],
                            cfg.get("method", "?"), cfg.get("task", "?"))
        except Exception:
            pass
    return best[1:] if best else None


def _all_predict_runs(results_dir):
    out = []
    for p in glob.glob(os.path.join(results_dir, "**", "predict", "**", "*.json"),
                       recursive=True):
        try:
            d = json.loads(open(p).read())
            cfg = d.get("config", {})
            pp = d.get("per_probe", [])
            if not pp:
                continue
            out.append({
                "model": cfg.get("model_name", "?").split("/")[-1],
                "task": cfg.get("task", "?"),
                "method": cfg.get("method", "?"),
                "warmup": d.get("kernel_warmup_steps", 0),
                "lr": cfg.get("lr"),
                "spearman": d["correlations"].get("spearman", float("nan")),
                "pearson": d["correlations"].get("pearson", float("nan")),
                "F_hat": [x["F_hat"] for x in pp],
                "measured": [x["measured"] for x in pp],
            })
        except Exception:
            pass
    return out


def fig3_mechanism(mech_dir, out_dir, results_dir=None):
    """Fig 3 (REAL DATA ONLY): the NTK predicts forgetting on real LLMs, and the
    SFT-mean vs GRPO-covariance signature shows up as a drift-distribution gap."""
    plt = _plt()
    if plt is None:
        return
    import numpy as _np
    runs = _all_predict_runs(results_dir) if results_dir else []
    runs = [r for r in runs if _np.isfinite(r["spearman"])]
    if not runs:
        print("  (no real predictor results; skipping Fig 3)")
        return

    fig = plt.figure(figsize=(5.5, 5.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.25])
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]),
            fig.add_subplot(grid[1, :])]

    # (a) predictor scatter on the strongest real run
    best = max(runs, key=lambda r: abs(r["spearman"]) * min(len(r["F_hat"]), 600))
    fh, me = _np.array(best["F_hat"]), _np.array(best["measured"])
    axes[0].scatter(fh, me, s=10, alpha=0.4, color="#0077b6")
    if (fh ** 2).sum() > 0:
        k = float((fh @ me) / (fh @ fh)); xx = _np.array([fh.min(), fh.max()])
        axes[0].plot(xx, k * xx, color="#454b54", lw=1.5)
    axes[0].set_xlabel("kernel score $\hat{F}$")
    axes[0].set_ylabel("measured forgetting (−Δ log π)")
    axes[0].set_title(f"(a) Selected strongest run (n={len(fh)})\n"
                      f"Spearman={best['spearman']:.2f}; Pearson={best['pearson']:.2f}")

    # (b) SFT-mean vs GRPO-covariance: measured drift distribution (matched pair)
    pairs = {}
    for r in runs:
        pairs.setdefault((r["model"], r["task"]), {})[r["method"]] = r
    pair = next((v for v in pairs.values() if "sft" in v and "grpo" in v), None)
    if pair:
        s = _np.array(pair["sft"]["measured"]); g = _np.array(pair["grpo"]["measured"])
        parts = axes[1].violinplot([s, g], showmeans=True)
        axes[1].set_xticks([1, 2]); axes[1].set_xticklabels(
            [f"SFT (mean={s.mean():+.1f})", f"GRPO (mean={g.mean():+.1f})"])
        axes[1].axhline(0, ls="--", color="gray", lw=0.8)
        axes[1].set_ylabel("measured forgetting (−Δ log π)")
        mdl = pair["sft"]["model"]
        axes[1].set_title(f"(b) Measured drift distributions\n{mdl}")
    else:
        axes[1].set_title("3b — (need matched SFT+GRPO predict runs)")

    # (c) predictor generality: Spearman across all real runs
    order = sorted(range(len(runs)), key=lambda i: runs[i]["spearman"])
    labs = [f"{runs[i]['model']}/{runs[i]['method']}" +
            (f" wu{runs[i]['warmup']}" if runs[i]["warmup"] else "") for i in order]
    vals = [runs[i]["spearman"] for i in order]
    cols = ["#2864b7" if runs[i]["method"] == "sft" else "#c77826" for i in order]
    axes[2].barh(range(len(vals)), vals, color=cols)
    axes[2].set_yticks(range(len(vals))); axes[2].set_yticklabels(labs, fontsize=7)
    axes[2].axvline(0, color="#454b54", lw=0.8)
    axes[2].set_xlabel("Spearman correlation: kernel score vs. measured drift")
    axes[2].set_title("(c) Correlations across runs (blue: SFT; orange: GRPO)")

    fig.suptitle("Kernel-score diagnostics")
    fig.tight_layout()
    p = os.path.join(out_dir, "fig3_mechanism.png")
    save_paper_figure(fig, p, height=5.6)
    print(f"  wrote {p}")


def _plt():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        print("  (matplotlib unavailable; skipping figure)")
        return None


# Validated categorical palette (dataviz reference, slots 1-3; CVD dE>=21):
# blue=SFT / numeric, aqua=SFT+smooth / classification-QA, yellow=GRPO.
_C_BLUE, _C_AQUA, _C_YELLOW = "#2864b7", "#858b94", "#c77826"
_TRACE8 = ("trace_cstance-trace_fomc-trace_meetingbank-trace_py150-"
           "trace_scienceqa-trace_numglue_cm-trace_numglue_ds-trace_20minuten")
_DISCRETE = ["trace_cstance", "trace_fomc", "trace_scienceqa",
             "trace_numglue_cm", "trace_numglue_ds"]
_TASK_SHORT = {"trace_cstance": "C-STANCE", "trace_fomc": "FOMC",
               "trace_scienceqa": "ScienceQA", "trace_numglue_cm": "NumGLUE-cm",
               "trace_numglue_ds": "NumGLUE-ds"}
_NUMERIC = {"trace_numglue_cm", "trace_numglue_ds"}
_QWEN3_B = {"qwen3-0.6b": 0.6, "qwen3-1.7b": 1.7, "qwen3-4b": 4.0,
            "qwen3-8b": 8.0, "qwen3-14b": 14.0}


def _load_trace_uncond(results_dir):
    """{(model, method, seed): {task: evicted_all_ops}} — random-probe (UNconditioned)
    recovery from the TRACE-8 continual runs."""
    out = {}
    for path in glob.glob(os.path.join(results_dir, "continual", f"*_{_TRACE8}_*.json")):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        model, method, seed = os.path.basename(path).replace(
            f"_{_TRACE8}", "")[:-5].split("_")
        out[(model, method, seed)] = {
            t: r["evicted_all_ops"]
            for t, r in (d.get("recovery_on_forgotten") or {}).items()
            if isinstance(r, dict) and "evicted_all_ops" in r}
    return out


def _load_trace_conditioned(results_dir):
    """{(model, method, seed): {task: {known, ev}}} — recovery restricted to the
    correct-at-j subset (recondition runs)."""
    out = {}
    for path in glob.glob(os.path.join(results_dir, "recondition", f"*_{_TRACE8}_*.json")):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        model, method, seed = os.path.basename(path).replace(
            f"_{_TRACE8}", "")[:-5].split("_")
        out[(model, method, seed)] = {
            t: {"known": r["known_rate_at_j"], "ev": r["evicted_all_ops"]}
            for t, r in (d.get("conditioned_recovery") or {}).items()
            if isinstance(r, dict) and "evicted_all_ops" in r}
    return out


def _permodel_means(cells, task, value):
    """Per-model means over seeds. cells: {(model,method,seed): {task: ...}};
    value(entry) extracts the scalar."""
    per = defaultdict(list)
    for (model, _meth, _seed), tasks in cells.items():
        if task in tasks:
            per[model].append(value(tasks[task]))
    return [mean(v) for v in per.values()]


def _grouped_bars(ax, groups, permodel_fn, ylabel, title, zero_marker=True):
    """Two grouped bar series over _DISCRETE with per-model dots + value labels.
    groups: [(label, color, cells, value_fn)]."""
    import numpy as np
    x = np.arange(len(_DISCRETE)); w = 0.38
    for i, (label, col, cells, val) in enumerate(groups):
        off = (i - 0.5) * w
        ys, dots = [], []
        for t in _DISCRETE:
            vals = permodel_fn(cells, t, val)
            dots.append(vals)
            ys.append(mean(vals) if vals else float("nan"))
        ax.bar(x + off, ys, w, color=col, label=label,
               edgecolor="white", linewidth=2)
        for xi, vals in zip(x + off, dots):
            ax.scatter([xi] * len(vals), vals, s=10, color="#52514e",
                       alpha=0.6, zorder=3)
        for xi, v in zip(x + off, ys):
            if v != v:
                continue
            if zero_marker and v < 0.005:   # visible data-end for a zero bar
                ax.scatter([xi], [0], s=34, marker="s", color=col, zorder=3,
                           clip_on=False)
            if v >= .005:
                ax.annotate(f"{v:.2f}", (xi, v), ha="center", va="bottom",
                            xytext=(0, 3), textcoords="offset points", fontsize=8)
    ax.set_xticks(x, [_TASK_SHORT[t] for t in _DISCRETE], fontsize=9,
                  rotation=12, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True); ax.set_ylim(bottom=0)


def fig_trace_eviction(results_dir, out_dir):
    """The never-learned confound (TRACE-8, SFT): (a) TRUE eviction measured on
    random probes vs on the correct-at-j subset; (b) the apparent eviction of a
    cell tracks its never-learned share -- i.e. it was acquisition, not eviction."""
    import matplotlib.pyplot as plt
    import numpy as np

    unc = _load_trace_uncond(results_dir)
    con = _load_trace_conditioned(results_dir)
    if not unc or not con:
        print("  fig_trace_eviction: missing continual/recondition results"); return
    sft_u = {k: v for k, v in unc.items() if k[1] == "sft"}
    sft_c = {k: v for k, v in con.items() if k[1] == "sft"}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))

    # (a) grouped bars: unconditioned vs conditioned, SFT pooled over models
    _grouped_bars(
        ax,
        [("random probes", _C_BLUE, sft_u, lambda e: e),
         ("previously correct probes", _C_AQUA, sft_c, lambda e: e["ev"])],
        _permodel_means,
        "unrecovered fraction\n(tested operator suite)",
        "(a) Probe selection (SFT)")
    ax.set_xticks(range(5), ["C-STANCE", "FOMC", "ScienceQA", "NumG.-cm", "NumG.-ds"],
                  rotation=35, ha="right")

    # (b) apparent eviction vs never-learned share, per cell x task (both methods
    # pooled). Two facts, both explaining the old "task-type" figure: every point
    # respects apparent eviction <= never-learned share (with conditioned eviction
    # ~0 in (a), the "evicted" probes ARE never-learned items); and only numeric
    # never-learned items are unreachable -- classification labels stay sampleable.
    for isnum, col, mk, lab in ((True, _C_BLUE, "o", "numeric reasoning"),
                                (False, "#9b9a97", "^", "classification / QA")):
        xs, ys = [], []
        for key, tasks in con.items():
            if key not in unc:
                continue
            for t, e in tasks.items():
                if t in unc[key] and (t in _NUMERIC) == isnum:
                    xs.append(1.0 - e["known"]); ys.append(unc[key][t])
        ax2.scatter(xs, ys, s=18, color=col, marker=mk, alpha=0.6, label=lab,
                    edgecolors="white", linewidths=0.4)
    ax2.plot([0, 1], [0, 1], color="#52514e", lw=1, ls="--", zorder=0)
    ax2.annotate("equal fractions", (0.44, 0.50), rotation=38,
                 fontsize=8, color="#52514e")
    ax2.set_xlim(0, 1.02); ax2.set_ylim(0, 1.02)
    ax2.set_xlabel("fraction incorrect immediately after task $j$")
    ax2.set_ylabel("unrecovered fraction (random probes)")
    ax2.set_title("(b) Acquisition and later accessibility", fontsize=10)
    ax2.legend(frameon=False, fontsize=9, loc="upper left")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(alpha=0.25); ax2.set_axisbelow(True)
    fig.tight_layout()
    os.makedirs(os.path.join(out_dir, "trace"), exist_ok=True)
    p = os.path.join(out_dir, "trace", "fig_trace_eviction.png")
    save_paper_figure(fig, p); plt.close(fig)
    print(f"  wrote {p}")


def fig_trace_conditioned(results_dir, out_dir):
    """De-confounded SFT-vs-GRPO comparison on TRACE-8: (a) how much of each task
    was actually learned at time j; (b) conditioned TRUE eviction (~0 for both)."""
    import matplotlib.pyplot as plt

    con = _load_trace_conditioned(results_dir)
    if not con:
        print("  fig_trace_conditioned: no recondition results"); return
    sft = {k: v for k, v in con.items() if k[1] == "sft"}
    grpo = {k: v for k, v in con.items() if k[1] == "grpo"}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    _grouped_bars(
        ax,
        [("SFT", _C_BLUE, sft, lambda e: e["known"]),
         ("GRPO", _C_YELLOW, grpo, lambda e: e["known"])],
        _permodel_means,
        "fraction correct at time j\n(greedy, right after training the task)",
        "(a) Task knowledge acquired at time j", zero_marker=False)
    _grouped_bars(
        ax2,
        [("SFT", _C_BLUE, sft, lambda e: e["ev"]),
         ("GRPO", _C_YELLOW, grpo, lambda e: e["ev"])],
        _permodel_means,
        "truly evicted fraction of known items",
        "(b) What was learned stays reachable: conditioned\n"
        "TRUE eviction ≈ 0 for both methods")
    ax2.set_ylim(0, 0.10)
    fig.tight_layout()
    os.makedirs(os.path.join(out_dir, "trace"), exist_ok=True)
    p = os.path.join(out_dir, "trace", "fig_trace_conditioned.png")
    fig.savefig(p, dpi=200); plt.close(fig)
    print(f"  wrote {p}")


def _sft_ref_evicted(results_dir, fam):
    """Mean sampling-evicted fraction of plain-SFT dbpedia cells at the paper
    recipe for a family (extk + fmttest)."""
    vals = []
    for sub in ("extk", "fmttest"):
        for p in glob.glob(os.path.join(results_dir, sub, fam, "dbpedia_sft_seed*.json")):
            try:
                d = json.loads(open(p).read())
            except Exception:
                continue
            rs = d.get("recovery_suite") or {}
            if rs.get("evicted_fraction") is not None:
                vals.append(rs["evicted_fraction"])
    return (mean(vals), len(vals)) if vals else (None, 0)


def fig_cure(results_dir, out_dir):
    """The label-smoothing cure, validated per regime: sampling-evicted floor
    vs smoothing strength on each family's own paper recipe (smoothcure_paper
    grid, 3 seeds/cell), against the plain-SFT reference at the same recipe."""
    import matplotlib.pyplot as plt
    import numpy as np

    panels = [("qwen3-4b", "(a) Qwen3-4B, moderate adaptation"),
              ("llama-3.2-3b", "(b) Llama-3.2-3B, heavy adaptation")]
    eps_tags = [("eps005", 0.05), ("eps01", 0.1), ("eps02", 0.2)]
    grid = defaultdict(list)   # (fam, eps) -> per-seed evicted
    for tag, eps in eps_tags:
        for p in glob.glob(os.path.join(results_dir, "smoothcure_paper", tag,
                                        "*", "dbpedia_sft_smooth_seed*.json")):
            try:
                d = json.loads(open(p).read())
            except Exception:
                continue
            fam = p.replace(os.sep, "/").split("/")[-2]
            rs = d.get("recovery_suite") or {}
            if rs.get("evicted_fraction") is not None:
                grid[(fam, eps)].append(rs["evicted_fraction"])
    if not grid:
        print("  (no smoothcure_paper results; skipping fig_cure)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), sharey=True)
    for ax, (fam, title) in zip(axes, panels):
        x = np.arange(len(eps_tags))
        ys = [mean(grid[(fam, e)]) if grid[(fam, e)] else float("nan")
              for _, e in eps_tags]
        bars = ax.bar(x, ys, 0.55, color=_C_AQUA, edgecolor="white", linewidth=2,
                      label="SFT + label smoothing")
        for xi, (_, e) in zip(x, eps_tags):
            pts = grid[(fam, e)]
            ax.scatter([xi] * len(pts), pts, s=14, color="#52514e", zorder=3)
            v = mean(pts) if pts else float("nan")
            if v == v and v < 0.005:
                ax.scatter([xi], [0], s=42, marker="s", color=_C_AQUA, zorder=3,
                           clip_on=False)
        ref, n = _sft_ref_evicted(results_dir, fam)
        if ref is not None:
            ax.axhline(ref, color=_C_BLUE, lw=1.4, ls="--")
            ax.annotate(f"plain SFT ({ref*100:.0f}%, {n} seeds)", (0.02, ref),
                        xycoords=("axes fraction", "data"), ha="left", va="bottom",
                        fontsize=8.5, color=_C_BLUE,
                        xytext=(0, 3), textcoords="offset points")
        ax.axhline(0, color=_C_YELLOW, lw=1.4, ls=":")
        ax.annotate("GRPO: 0% (dotted)", (0.98, 0.15), xycoords=("axes fraction", "data"),
                    ha="right", fontsize=8.5, color=_C_YELLOW)
        ax.set_xticks(x, [f"\u03b5 = {e}" for _, e in eps_tags])
        ax.set_title(title, fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
        ax.set_ylim(0, 0.85)
    axes[0].set_ylabel("sampling-evicted fraction\n(best-of-96 \u00d7 temps {1, 1.5, 2})")
    fig.suptitle("Label smoothing under two adaptation recipes (3 seeds per cell)", fontsize=10.5, y=1.0)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_cure.png")
    save_paper_figure(fig, p); plt.close(fig)
    print(f"  wrote {p}")


_PARETO_STYLE = {   # family hue + variant marker/linestyle; direct-labeled
    "sft":        (_C_BLUE,   "o", "-",  "SFT"),
    "sft_kl":     (_C_BLUE,   "s", "--", "SFT + KL leash"),
    "sft_smooth": (_C_AQUA,   "^", "-",  "SFT + smoothing"),
    "replay":     ("#9b9a97", "D", "--", "SFT + replay"),
    "grpo":       (_C_YELLOW, "o", "-",  "GRPO"),
    "grpo_kl":    (_C_YELLOW, "s", "--", "GRPO + KL"),
}


def fig_pareto(results_dir, out_dir):
    """Plasticity-retention Pareto over training checkpoints (Qwen3-4B, heavy
    recipe): (a) probe retention vs new-task accuracy per checkpoint; (b) exact
    KL(ckpt || base) at probe gold positions per step."""
    import matplotlib.pyplot as plt

    curves = {}
    for p in glob.glob(os.path.join(results_dir, "pareto_runs", "pareto", "*.json")):
        try:
            d = json.loads(open(p).read())
        except Exception:
            continue
        m = d.get("config", {}).get("method")
        if m in _PARETO_STYLE:
            curves[m] = d["curve"]
    if not curves:
        print("  (no pareto results; skipping)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for m, rows in sorted(curves.items()):
        col, mk, ls, lbl = _PARETO_STYLE[m]
        xs = [r["new_task_acc"] for r in rows]
        ys = [r["probe_reach16"] for r in rows]
        axes[0].scatter(xs, ys, s=26, marker=mk, color=col, alpha=0.85,
                        edgecolors="white", linewidths=0.6, label=lbl)
        fx, fy = xs[-1], ys[-1]
        axes[0].scatter([fx], [fy], s=80, marker=mk, color=col,
                        edgecolors="#52514e", linewidths=1.2, zorder=4)
        steps = [r["ckpt"] if isinstance(r["ckpt"], int) else 600 for r in rows]
        axes[1].plot(steps, [r["kl_to_base"] for r in rows], marker=mk, ms=4,
                     ls=ls, color=col, lw=1.6, label=lbl)
    axes[0].set_xlabel("task accuracy (training-pool evaluation)")
    axes[0].set_ylabel("probe retention (best-of-16, T=1)")
    axes[0].set_title("(a) Task fit and retention\nlarge markers: final checkpoints",
                      fontsize=9.5)
    axes[0].set_xlim(-0.03, 1.03); axes[0].set_ylim(-0.03, 1.06)
    axes[0].legend(frameon=False, fontsize=8, loc="center left")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("training step (snapshot every 50)")
    axes[1].set_ylabel("KL(checkpoint \u2016 base), gold positions")
    axes[1].set_title("(b) Divergence during training", fontsize=9.5)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25); ax.set_axisbelow(True)
    fig.suptitle("Qwen3-4B, heavy LoRA: six training recipes",
                 fontsize=10.5, y=1.0)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_pareto.png")
    save_paper_figure(fig, p); plt.close(fig)
    print(f"  wrote {p}")


def fig_sharpness(results_dir, out_dir):
    """Eviction tracks target sharpness: sampling-evicted fraction after
    fine-tuning on DBpedia (sharp single-token labels) vs GSM8K (generative
    chain-of-thought), SFT vs GRPO, both families."""
    import matplotlib.pyplot as plt
    import numpy as np

    def collect(sub, fam, meth):
        out = []
        pats = ([os.path.join(results_dir, s, fam, f"dbpedia_{meth}_seed*.json")
                 for s in ("extk", "fmttest")] if sub == "dbpedia"
                else [os.path.join(results_dir, "gsm8k_floor", fam, f"gsm8k_{meth}_seed*.json")])
        for pat in pats:
            for p in glob.glob(pat):
                try:
                    d = json.loads(open(p).read())
                except Exception:
                    continue
                rs = d.get("recovery_suite") or {}
                if rs.get("evicted_fraction") is not None:
                    out.append(rs["evicted_fraction"])
        return out

    fams = [("qwen3-4b", "Qwen3-4B"), ("llama-3.2-3b", "Llama-3.2-3B")]
    groups = [("dbpedia", "sft", _C_BLUE, 1.0, "SFT \u00b7 DBpedia (sharp labels)"),
              ("gsm8k", "sft", _C_BLUE, 0.45, "SFT \u00b7 GSM8K (generative CoT)"),
              ("dbpedia", "grpo", _C_YELLOW, 1.0, "GRPO \u00b7 DBpedia"),
              ("gsm8k", "grpo", _C_YELLOW, 0.45, "GRPO \u00b7 GSM8K")]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    x = np.arange(len(fams)); w = 0.2
    for i, (task, meth, col, alpha, lbl) in enumerate(groups):
        ys, pts_all = [], []
        for fam, _ in fams:
            pts = collect(task, fam, meth)
            pts_all.append(pts)
            ys.append(mean(pts) if pts else float("nan"))
        xs = x + (i - 1.5) * w
        ax.bar(xs, ys, w, color=col, alpha=alpha, edgecolor="white", linewidth=2,
               label=lbl)
        for xi, v, pts in zip(xs, ys, pts_all):
            if v != v:
                continue
            ax.scatter([xi] * len(pts), pts, s=12, color="#52514e", zorder=3)
            if v < 0.005:
                ax.scatter([xi], [0], s=38, marker="s", color=col, alpha=alpha,
                           zorder=3, clip_on=False)
            ax.annotate(f"{v*100:.1f}%", (xi, max([v] + pts)), ha="center",
                        va="bottom", xytext=(0, 4), textcoords="offset points",
                        fontsize=8)
    ax.set_xticks(x, [n for _, n in fams])
    ax.set_ylabel("sampling-evicted fraction")
    ax.set_title("Post-interference accessibility: DBpedia and GSM8K",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True); ax.set_ylim(bottom=0)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_sharpness.png")
    save_paper_figure(fig, p); plt.close(fig)
    print(f"  wrote {p}")


def fig_temporal(results_dir, out_dir):
    """The temporal-sampling operator: best-of-N across training checkpoints
    recovers part of the final model's evicted set at high cost; a large
    residual floor survives."""
    import matplotlib.pyplot as plt

    rows = []
    seen_models = set()
    # temporal2 first: the stable-recipe reruns supersede the original cells
    paths = sorted(glob.glob(os.path.join(results_dir, "temporal2", "temporal", "*.json"))) \
        + sorted(glob.glob(os.path.join(results_dir, "temporal", "temporal", "*.json")))
    for p in paths:
        try:
            d = json.loads(open(p).read())
        except Exception:
            continue
        model = os.path.basename(p).split("__")[0]
        if model in seen_models:
            continue
        seen_models.add(model)
        # validity gate: the cell's TRAINING must have succeeded, else its
        # "evicted" set is the never-learned artifact (bit us on both Llamas)
        run_p = glob.glob(os.path.join(os.path.dirname(os.path.dirname(p)),
                                       model, "dbpedia_*_seed*.json"))
        acc = None
        for rp in run_p:
            try:
                acc = json.loads(open(rp).read()).get("new_task_acc")
            except Exception:
                pass
        if acc is not None and acc < 0.5:
            print(f"  (fig_temporal: excluding {model}, task acc {acc:.2f} — failed acquisition)")
            continue
        rows.append((model, d["evicted_sampling_final"], d["evicted_after_temporal"],
                     d.get("temporal_cost_samples_median")))
        recovered = (d["evicted_sampling_final"] - d["evicted_after_temporal"]) / d["evicted_sampling_final"]
        if abs(recovered - d["temporal_recovers_of_evicted"]) > 1e-9:
            raise ValueError(f"inconsistent temporal recovery in {p}")
        print(f"  {model}: temporal recovery {recovered:.2%}")
    if not rows:
        print("  (no temporal results; skipping)")
        return

    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for y, (model, final, resid, cost) in enumerate(rows):
        ax.plot([resid, final], [y, y], color="#d5d2ca", lw=3, zorder=1,
                solid_capstyle="round")
        ax.scatter([final], [y], s=70, color=_C_BLUE, zorder=3)
        ax.scatter([resid], [y], s=70, color=_C_AQUA, marker="s", zorder=3)
        ax.annotate(f"{final:.2f}", (final, y), xytext=(8, -3),
                    textcoords="offset points", fontsize=8.5, color=_C_BLUE)
        ax.annotate(f"{resid:.2f}", (resid, y), xytext=(-8, -3), ha="right",
                    textcoords="offset points", fontsize=8.5, color=_C_AQUA)
        if cost:
            ax.annotate(f"median {cost:.0f} samples/item", ((final + resid) / 2, y),
                        xytext=(0, 8), textcoords="offset points", ha="center",
                        fontsize=8, color="#6b7683")
    ax.set_yticks(range(len(rows)), [m for m, *_ in rows])
    ax.set_xlabel("sampling-evicted fraction")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, len(rows) - 0.3)
    ax.scatter([], [], s=70, color=_C_BLUE, label="final model")
    ax.scatter([], [], s=70, color=_C_AQUA, marker="s", label="after sampling 5 checkpoints")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("Unrecovered fractions before and after temporal sampling", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25); ax.set_axisbelow(True)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_temporal.png")
    save_paper_figure(fig, p, height=2.5); plt.close(fig)
    print(f"  wrote {p}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/recoverable_forgetting")
    ap.add_argument("--mechanism", default="results/mechanism")
    ap.add_argument("--scaling", default="results/recoverable_forgetting/scaling")
    ap.add_argument("--experiment", default=None,
                    help="path substring to restrict to ONE experiment, e.g. cls_heavy/qwen3-4b")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    apply_style()
    if args.experiment:
        print(f"  [experiment filter: {args.experiment!r}]")
    by_method = load_results(args.results, path_filter=args.experiment)
    if by_method:
        rows = summarise(by_method)
        write_summary(rows, args.out)
        print("\nHeadline table:")
        for r in rows:
            print(f"  {METHOD_LABEL.get(r['method'], r['method']):>12}  "
                  f"raw={r['raw_drop']:.3f}  PF={r['PF']:.3f}  rho={r['rho']:.2f}  "
                  f"supPF={r['support_PF']:.2f}")
        fig1_decomposition(by_method, args.out)
        fig2_pf_curve(by_method, args.out)
        fig_forget_at_k(by_method, args.out)
    else:
        print(f"  (no results under {args.results})")
    fig3_mechanism(args.mechanism, args.out, results_dir=args.results)
    fig_scaling(args.scaling, args.out)
    fig_recovery(args.results, args.out)
    fig_confound(args.results, args.out)
    fig_continual(args.results, args.out)
    fig_trace_eviction(args.results, args.out)
    fig_trace_conditioned(args.results, args.out)
    fig_cure(args.results, args.out)
    fig_pareto(args.results, args.out)
    fig_sharpness(args.results, args.out)
    fig_temporal(args.results, args.out)


if __name__ == "__main__":
    main()
