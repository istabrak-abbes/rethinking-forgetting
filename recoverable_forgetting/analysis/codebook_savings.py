"""Counterfactual savings + SFT-vs-GRPO divergence for the real-model lever.

Reads the acquired/novice(/exposure) branch JSONs from the SFT arm and the GRPO
arm, and computes the paper's oral-lever quantities:

  * code_drop per branch/arm (did the interference actually evict?),
  * counterfactual savings S = C_novice(tau) / C_acquired(tau), where C(tau) is
    the smallest restudy budget k reaching tau (log-interpolated; censored at
    the max budget), tau = 0.8 * acquired post-A target-code accuracy,
  * the SFT-vs-GRPO divergence (savings and code_drop under each interference),
  * the oracle-Pass@N dual error: best-of-N reach on the never-acquired novice
    (a metric that "recovers" the novice is falsely crediting memory).

Also renders paper/figures/fig_counterfactual.png. Numbers are printed for the
GO gate; the figure is only drawn if >=1 seed is complete per arm.

Usage:
  python -m recoverable_forgetting.analysis.codebook_savings \
      --sft results/recoverable_forgetting/codebook_llama3b_sharp \
      --grpo results/recoverable_forgetting/codebook_llama3b_sharp_grpo \
      [--fig paper/figures/fig_counterfactual.png]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

from .codebook_gate import cost_to_target


def _load_arm(results_dir: str, subdir: str = "codebook_memory"):
    by_seed = defaultdict(dict)
    for p in glob.glob(str(Path(results_dir) / subdir / "*.json")):
        d = json.loads(Path(p).read_text())
        if "post_B" not in d or d.get("status") == "acquisition_only":
            continue
        by_seed[d["config"]["seed"]][d["branch"]] = d
    return by_seed


def _gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def _code_drop(run):
    return (run["post_A"]["target_code"]["greedy"]
            - run["post_B"]["target_code"]["greedy"])


def _arm_savings(by_seed, label, min_code_drop=0.20):
    """Return list of per-seed dicts with savings + diagnostics.

    A seed's savings is VALID only if the acquired codebook was actually
    evicted (code_drop_acq >= min_code_drop). Without eviction the acquired
    branch never lost the knowledge (C_acq = 0), so a large "savings" is an
    artifact of nothing having been forgotten -- not evidence of cheap recovery.
    That guard is what makes this a memory-advantage test rather than a
    tautology; it is the same criterion as the pre-registered codebook gate.
    """
    rows = []
    for seed, br in sorted(by_seed.items()):
        if "acquired" not in br or "novice" not in br:
            continue
        acq, nov = br["acquired"], br["novice"]
        drop = _code_drop(acq)
        tau = min(0.80, 0.80 * acq["post_A"]["target_code"]["greedy"])
        budgets = [r["k"] for r in acq.get("restudy", [])] or [128]
        c_acq = cost_to_target(acq, tau)
        c_nov = cost_to_target(nov, tau)
        max_b = max(budgets)
        censored = c_nov is None
        evicted = drop >= min_code_drop
        savings = None
        if evicted and c_acq is not None and c_acq > 0:
            savings = (max_b if censored else c_nov) / c_acq
        rows.append({
            "seed": seed, "tau": tau, "evicted": evicted,
            "code_drop_acq": drop, "code_drop_nov": _code_drop(nov),
            "c_acq": c_acq, "c_nov": (max_b if censored else c_nov),
            "censored": censored, "savings": savings,
            "novice_reach16": nov["post_B"]["target_code"].get("reach"),
            "acq_reach16": acq["post_B"]["target_code"].get("reach"),
            "b_acc_acq": acq.get("b_task_acc"), "b_acc_nov": nov.get("b_task_acc"),
            "restudy_acq": [(r["k"], r["target_code"]["greedy"]) for r in acq.get("restudy", [])],
            "restudy_nov": [(r["k"], r["target_code"]["greedy"]) for r in nov.get("restudy", [])],
        })
        flag = "" if evicted else "  [NO EVICTION -> savings invalid]"
        print(f"  [{label}] seed {seed}: code_drop acq={drop:+.3f} "
              f"nov={_code_drop(nov):+.3f}  tau={tau:.3f}  "
              f"C_acq={c_acq} C_nov={rows[-1]['c_nov']}{'+' if censored else ''}  "
              f"savings={savings if savings is None else round(savings,2)}  "
              f"novice_reach16={rows[-1]['novice_reach16']}{flag}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--grpo", default=None)
    ap.add_argument("--subdir", default="codebook_memory",
                    help="results subdir (codebook_memory | facts_memory)")
    ap.add_argument("--fig", default="paper/figures/fig_counterfactual.png")
    ap.add_argument("--min-savings", type=float, default=2.0)
    args = ap.parse_args(argv)

    print("=== SFT interference arm ===")
    sft = _arm_savings(_load_arm(args.sft, args.subdir), "SFT")
    grpo = []
    if args.grpo:
        print("=== GRPO interference arm ===")
        grpo = _arm_savings(_load_arm(args.grpo, args.subdir), "GRPO")

    sft_sav = [r["savings"] for r in sft if r["savings"]]
    grpo_drop = [r["code_drop_acq"] for r in grpo]
    sft_drop = [r["code_drop_acq"] for r in sft]
    geo = _gmean(sft_sav)
    print("\n==== SUMMARY ====")
    print(f"  SFT  code_drop(acq): {[round(x,3) for x in sft_drop]}  (mean {sum(sft_drop)/len(sft_drop):.3f})"
          if sft_drop else "  SFT  code_drop: n/a")
    if grpo_drop:
        print(f"  GRPO code_drop(acq): {[round(x,3) for x in grpo_drop]}  (mean {sum(grpo_drop)/len(grpo_drop):.3f})")
        print("  DIVERGENCE (eviction): SFT evicts, GRPO preserves"
              if (sum(sft_drop)/max(len(sft_drop),1) - sum(grpo_drop)/len(grpo_drop)) > 0.2
              else "  DIVERGENCE: not clearly separated")
    print(f"  SFT savings per-seed: {[round(x,2) for x in sft_sav]}  geo-mean={geo:.2f}x")
    nov_reach = [r["novice_reach16"] for r in sft if r["novice_reach16"] is not None]
    if nov_reach:
        print(f"  Novice best-of-16 reach (Pass@N false-positive check): {[round(x,3) for x in nov_reach]} "
              f"(should be ~0; nonzero => oracle Pass@N would falsely 'recover' the novice)")
    go = len(sft_sav) >= 3 and geo >= args.min_savings
    print(f"  GATE (cost-ratio, secondary): valid_savings_seeds={len(sft_sav)} geo-mean={geo:.2f}x -> "
          f"{'GO' if go else 'NOT MET'}")

    # Primary, censoring-free metric for steep-savings regimes: recall at a
    # matched restudy budget, acquired vs matched novice (mean over seeds). The
    # acquired advantage shows at every budget without depending on a threshold.
    if any(r["restudy_acq"] for r in sft):
        ka, va = _mean_curve(sft, "restudy_acq")
        kn, vn = _mean_curve(sft, "restudy_nov")
        vn_map = dict(zip(kn, vn))
        print("  RECALL @ matched restudy budget (acquired vs novice, mean over seeds):")
        for k, a in zip(ka, va):
            n = vn_map.get(k, float("nan"))
            ratio = f"  ratio={a/n:.1f}x" if n and n > 0 else ""
            print(f"    {k:>4} steps: acquired={a:.3f}  novice={n:.3f}  gap={a-n:+.3f}{ratio}")

    # ---- figure (only if there is something to draw) ----
    # subdir-aware labels: the three settings differ in target noun, budget unit,
    # and novice construction. (Previously only facts_memory was special-cased, so
    # realknow/full-FT figures inherited codebook labels -- a mislabel bug.)
    LABELSETS = {
        "codebook_memory": dict(
            noun="codebook", drop_lbl="code drop (evicted)",
            xlbl="restudy budget $k$ (unique examples, log)",
            ylbl="recovered target-code accuracy", novice_lbl="novice (isomorphic)"),
        "facts_memory": dict(
            noun="acquired facts", drop_lbl="recall drop (evicted)",
            xlbl="restudy steps (log)", ylbl="recovered fact recall",
            novice_lbl="novice (disjoint facts)"),
        "realknow_memory": dict(
            noun="base-known set", drop_lbl="recall drop (evicted)",
            xlbl="restudy budget $k$ (microbatches, log)", ylbl="recovered answer recall",
            novice_lbl="novice (matched base-incorrect)"),
    }
    labels = LABELSETS.get(args.subdir, LABELSETS["codebook_memory"])
    if sft or grpo:
        try:
            _draw(args.fig, sft, grpo, labels)
            print(f"  figure -> {args.fig}")
        except Exception as e:
            print(f"  figure skipped: {type(e).__name__}: {e}")
    return go


def _mean_curve(rows, key):
    """Mean greedy accuracy per budget k across seeds."""
    agg = defaultdict(list)
    for r in rows:
        for k, v in r[key]:
            agg[k].append(v)
    ks = sorted(agg)
    return ks, [sum(agg[k]) / len(agg[k]) for k in ks]


def _draw(path, sft, grpo, labels=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 200, "savefig.dpi": 200,
    })
    L = labels or dict(noun="codebook", drop_lbl="code drop (evicted)",
                       xlbl="restudy budget $k$ (unique examples, log)",
                       ylbl="recovered target-code accuracy")
    BLUE, GREY = "#2a6fd0", "#8a8f99"
    has_cost = L["noun"] == "codebook"
    if has_cost:
        fig = plt.figure(figsize=(5.5, 4.5))
        grid = fig.add_gridspec(2, 2, height_ratios=[1.5, 1])
        ax = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
        cost_ax = fig.add_subplot(grid[1, :])
    else:
        fig, ax = plt.subplots(1, 2, figsize=(5.5, 3.0))

    # (a) eviction: acquired before/after sharp interference (SFT)
    x = range(len(sft))
    ax[0].bar([i - 0.18 for i in x], [r["code_drop_acq"] for r in sft], width=0.36,
              color=BLUE, label=L["drop_lbl"])
    ax[0].bar([i + 0.18 for i in x], [r["acq_reach16"] or 0 for r in sft], width=0.36,
              color="#c2d4f0", hatch="//", label="best-of-16 after interference")
    ax[0].set_xticks(list(x)); ax[0].set_xticklabels([f"s{r['seed']}" for r in sft])
    ax[0].set_ylabel("fraction"); ax[0].set_ylim(0, 1.05)
    ax[0].set_title("(a) Loss and remaining access")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left",
                 bbox_to_anchor=(-.03, -.12))

    # (b) recovery curves: acquired restudies far cheaper than matched novice
    ka, va = _mean_curve(sft, "restudy_acq")
    kn, vn = _mean_curve(sft, "restudy_nov")
    for r in sft:
        xs = [k for k, _ in r["restudy_acq"]]; ys = [v for _, v in r["restudy_acq"]]
        ax[1].plot(xs, ys, color=BLUE, alpha=0.22, lw=1)
        xs = [k for k, _ in r["restudy_nov"]]; ys = [v for _, v in r["restudy_nov"]]
        ax[1].plot(xs, ys, color=GREY, alpha=0.22, lw=1)
    ax[1].plot(ka, va, color=BLUE, lw=2, marker="o", ms=3.5, label="acquired")
    ax[1].plot(kn, vn, color=GREY, lw=2, marker="s", ms=3.5, ls="--", markerfacecolor="white", label="novice")
    ax[1].set_xscale("log")
    ax[1].set_xlabel(L["xlbl"])
    ax[1].set_ylabel(L["ylbl"])
    ax[1].set_title("(b) Matched-budget recovery")
    ax[1].set_ylim(-.02, 1.04)
    ax[1].legend(frameon=False, fontsize=8, loc="lower right")
    if has_cost:
        for y, row in enumerate(sft):
            # Use the measured grid, not the interpolated secondary cost metric.
            ca = next((k for k,v in row["restudy_acq"] if v >= row["tau"]), None)
            cn = next((k for k,v in row["restudy_nov"] if v >= row["tau"]), None)
            if ca is None or cn is None:
                raise ValueError("cost panel requires observed threshold crossings")
            cost_ax.plot([ca, cn], [y, y], color="#c7cbd1", lw=1.2)
            cost_ax.plot(ca, y, "o", color=BLUE, ms=5)
            cost_ax.plot(cn, y, "s", color=GREY, mfc="white", ms=5)
            for x in (ca, cn):
                cost_ax.annotate(str(x), (x,y), xytext=(5,4), textcoords="offset points")
        cost_ax.set_yticks(range(len(sft)), [f"seed {r['seed']}" for r in sft])
        cost_ax.set(xlim=(0, 80), ylim=(-.5, len(sft)-.3),
                    xlabel="unique examples to the per-seed recall criterion")
        cost_ax.set_title("(c) Examples to criterion: acquired (circles) vs. novice (squares)")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    from .figures import save_paper_figure
    save_paper_figure(fig, path, height=4.5 if has_cost else 3.0)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    sys.exit(0 if main() else 1)
