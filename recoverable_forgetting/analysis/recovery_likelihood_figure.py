"""Standalone descriptive recovery/likelihood figures from frozen replay audits.

No training, checkpoint replay, matching, regressions, or manuscript writes.
Each observation is one item in one training seed. The primary figure excludes
items already correct immediately before restudy; an all-item sensitivity uses
the same bins and explicitly measures post-restudy correctness instead.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .review_followup import validate_complete

SEEDS = (42, 43, 44, 46, 47, 48, 49)
SCORE = "strict_first_line"
LIKELIHOOD = "primary_gold_mean_token_logprob"
STUDIES = {
    "direct": {
        "directory": "review_20260908_pairs/realknow_llama3b_randomized",
        "design": "randomized", "acquisition_microbatches": 300,
        "title": "Direct restudy", "subtitle": "Two-set experiment; teach A, then restudy A or B",
    },
    "disjoint": {
        "directory": "review_20260907/realknow_llama3b_interaction",
        "design": "randomized_interaction", "acquisition_microbatches": 600,
        "title": "Disjoint restudy", "subtitle": "Three-set experiment; teach A + C, then restudy C only",
    },
}
COLORS = {"A": "#226CB0", "B": "#596B7B"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index_items(items):
    """Use explicit identities, never positional joins or a final-list entry."""
    indexed = {}
    for item in items:
        key = (item["item_index"], item["prompt_sha256"], tuple(item["gold_variants"]))
        if key in indexed:
            raise ValueError("duplicate item identity")
        if hashlib.sha256(item["prompt"].encode()).hexdigest() != item["prompt_sha256"]:
            raise ValueError("prompt hash mismatch")
        indexed[key] = item
    if len({item["prompt_sha256"] for item in items}) != len(items):
        raise ValueError("duplicate question within condition")
    return indexed


def join_outcomes(before, after):
    a, b = index_items(before), index_items(after)
    if a.keys() != b.keys():
        raise ValueError("baseline and endpoint identities differ")
    return [(key, a[key], b[key]) for key in sorted(a)]


def load_study(results: Path, study: str, budget: int = 8):
    spec = STUDIES[study]
    directory = results / spec["directory"]
    expected = {f"seed{s}.json" for s in SEEDS}
    if {p.name for p in directory.glob("seed*.json")} != expected:
        raise ValueError(f"incomplete or unexpected seed set in {directory}")
    rows, sources = [], []
    for seed in SEEDS:
        path = directory / f"seed{seed}.json"
        data = json.loads(path.read_text())
        if data.get("status") != "complete":
            raise ValueError(f"incomplete audit: {path}")
        validate_complete(data)
        audit = data["spec"]
        cfg, kw = audit["config"], audit["config"]["method_kwargs"]
        checks = (
            cfg["seed"] == seed, cfg["model_name"] == "meta-llama/Llama-3.2-3B",
            kw["rk_design"] == spec["design"], kw["rk_set_size"] == 150,
            kw["rk_phase_a_steps"] == spec["acquisition_microbatches"],
            cfg["task"] == "dbpedia", cfg["n_train_steps"] == 400,
            cfg["batch_size"] == 4, cfg["grad_accum"] == 2,
            cfg["lr"] == 0.0003, budget in audit["budgets"],
        )
        if not all(checks):
            raise ValueError(f"unexpected experimental recipe: {path}")
        if study == "direct" and not audit.get("paired_checkpoints_identical"):
            raise ValueError("direct comparison lacks a shared checkpoint")
        original_sources = []
        for field in ("source", "novice_source"):
            if field not in audit:
                continue
            original_path = Path(audit[field])
            if digest(original_path) != audit[field + "_sha256"]:
                raise ValueError(f"historical source changed: {original_path}")
            original_sources.append({"path": str(original_path), "sha256": digest(original_path)})
        cells = {tuple(cell["key"]): cell for cell in data["cells"]}
        baseline = cells[("baseline", 0, "none", 1.0)]["evaluation"]["canonical"]
        prompt_sets = [{r["prompt_sha256"] for r in baseline[c]["items"]} for c in "AB"]
        if prompt_sets[0] & prompt_sets[1]:
            raise ValueError("A/B target questions overlap")
        for condition in "AB":
            arm = condition if study == "direct" else "C"
            endpoint = cells[("historical", budget, arm, 1.0)]["evaluation"]["canonical"][condition]
            if baseline[condition]["n"] != 150 or endpoint["n"] != 150:
                raise ValueError("unexpected target-set size")
            for key, pre, post in join_outcomes(baseline[condition]["items"], endpoint["items"]):
                ll = float(pre[LIKELIHOOD])
                if not math.isfinite(ll) or ll > 0:
                    raise ValueError("invalid pre-restudy log likelihood")
                rows.append({
                    "study": study, "seed": seed, "condition": condition,
                    "condition_label": "Acquired" if condition == "A" else "Withheld",
                    "item_index": key[0], "prompt_sha256": key[1],
                    "gold_variants_sha256": hashlib.sha256(json.dumps(key[2]).encode()).hexdigest(),
                    "pre_restudy_loglik_nats_per_token": ll,
                    "pre_restudy_correct": int(pre[SCORE]),
                    "post_restudy_correct": int(post[SCORE]),
                    "pre_restudy_legacy_correct": int(pre["legacy"]),
                    "post_restudy_legacy_correct": int(post["legacy"]),
                    "eligible_for_recovery": int(pre[SCORE] == 0),
                    "budget_microbatches": budget, "optimizer_updates": budget // cfg["grad_accum"],
                    "restudy_arm": arm, "source": str(path),
                })
        sources.append({
            "study": study, "seed": seed, "path": str(path), "sha256": digest(path),
            "original_sources": original_sources,
            "checkpoint_sha256": audit.get("checkpoint_sha256"),
            "saved_runner_sha256": audit.get("runner_sha256"),
            "saved_scoring_sha256": audit.get("scoring_sha256"),
        })
    return rows, sources


def make_edges(rows, width=2.0):
    if not math.isfinite(width) or width <= 0:
        raise ValueError("bin width must be finite and positive")
    lower = min(-width, math.floor(min(r["pre_restudy_loglik_nats_per_token"] for r in rows) / width) * width)
    return np.arange(lower, width / 2, width)


def assign_bin(value, edges):
    if value < edges[0] or value > edges[-1]:
        raise ValueError("likelihood outside bin coverage")
    return min(int(np.searchsorted(edges, value, side="right")) - 1, len(edges) - 2)


def summarize_bins(rows, edges, *, only_failed=True):
    """Equal weight to each observed seed's conditional rate; empty != zero."""
    eligible = [r for r in rows if not only_failed or r["eligible_for_recovery"]]
    groups = defaultdict(list)
    for row in eligible:
        bin_id = assign_bin(row["pre_restudy_loglik_nats_per_token"], edges)
        groups[row["study"], row["condition"], row["seed"], bin_id].append(row)
    seed_rows, summaries, contrasts = [], [], []
    for study in STUDIES:
        for condition in "AB":
            for bin_id, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
                rates = []
                observations = []
                for seed in SEEDS:
                    records = groups[study, condition, seed, bin_id]
                    successes = sum(r["post_restudy_correct"] for r in records)
                    rate = successes / len(records) if records else None
                    seed_rows.append({"study": study, "condition": condition, "bin_id": bin_id,
                                      "bin_left": float(left), "bin_right": float(right),
                                      "seed": seed, "n_items": len(records), "successes": successes,
                                      "recovery_probability": rate})
                    observations.extend(records)
                    if rate is not None:
                        rates.append(rate)
                summaries.append({
                    "study": study, "condition": condition, "bin_id": bin_id,
                    "bin_left": float(left), "bin_right": float(right), "bin_center": float((left+right)/2),
                    "n_items": len(observations), "n_seeds": len(rates),
                    "successes": sum(r["post_restudy_correct"] for r in observations),
                    "mean_seed_probability": mean(rates) if rates else None,
                    "sd_seed_probability": stdev(rates) if len(rates) > 1 else None,
                    "pooled_item_probability": mean(r["post_restudy_correct"] for r in observations) if observations else None,
                    "well_supported": len(observations) >= 20 and len(rates) >= 3,
                })
        for bin_id in range(len(edges)-1):
            paired = []
            for seed in SEEDS:
                a, b = (groups[study, c, seed, bin_id] for c in "AB")
                if a and b:
                    paired.append(mean(r["post_restudy_correct"] for r in a) -
                                  mean(r["post_restudy_correct"] for r in b))
            contrasts.append({"study": study, "bin_id": bin_id, "bin_left": float(edges[bin_id]),
                              "bin_right": float(edges[bin_id+1]), "n_paired_seeds": len(paired),
                              "mean_paired_gap": mean(paired) if paired else None,
                              "sd_paired_gap": stdev(paired) if len(paired) > 1 else None})
    assert sum(r["n_items"] for r in summaries) == len(eligible)
    return seed_rows, summaries, contrasts


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render(summaries, edges, output: Path, *, only_failed=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter, MaxNLocator

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#7C8996", "axes.labelcolor": "#182B3D",
                         "text.color": "#182B3D", "xtick.color": "#596B7B", "ytick.color": "#596B7B",
                         "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig = plt.figure(figsize=(13.4, 8.2), facecolor="white")
        grid = fig.add_gridspec(2, 2, height_ratios=[3.8, 1.15],
                               left=.075, right=.98, top=.74, bottom=.205, hspace=.12, wspace=.15)
        top_axes, hist_axes = [], []
        for col, (study, spec) in enumerate(STUDIES.items()):
            ax = fig.add_subplot(grid[0, col], sharey=top_axes[0] if top_axes else None)
            hist = fig.add_subplot(grid[1, col], sharex=ax,
                                   sharey=hist_axes[0] if hist_axes else None)
            top_axes.append(ax); hist_axes.append(hist)
            for condition, marker, style in (("A", "o", "-"), ("B", "s", "--")):
                bins = [r for r in summaries if r["study"] == study and r["condition"] == condition]
                x = np.array([r["bin_center"] for r in bins])
                y = np.array([r["mean_seed_probability"] if r["mean_seed_probability"] is not None else np.nan for r in bins])
                sd = np.array([r["sd_seed_probability"] if r["sd_seed_probability"] is not None else np.nan for r in bins])
                supported = np.array([r["well_supported"] for r in bins])
                sparse = np.isfinite(y) & ~supported
                low, high = np.maximum(0, y-sd), np.minimum(1, y+sd)
                color = COLORS[condition]
                ax.fill_between(x, low, high, where=supported, color=color, alpha=.13, linewidth=0)
                ax.plot(x, np.where(supported, y, np.nan), color=color, linestyle=style, lw=2.1,
                        marker=marker, ms=5.8, mfc=color if condition == "A" else "white", zorder=4)
                ax.scatter(x[sparse], y[sparse], color=color, marker=marker, s=18, alpha=.45, zorder=3)
                with_sd = sparse & np.isfinite(sd)
                ax.errorbar(x[with_sd], y[with_sd],
                            yerr=np.array([y[with_sd]-low[with_sd], high[with_sd]-y[with_sd]]),
                            fmt="none", color=color, alpha=.30, capsize=2, lw=.8)
                counts = np.array([r["n_items"] for r in bins])
                hist.stairs(counts, edges, fill=True, alpha=.07, color=color, lw=0)
                hist.stairs(counts, edges, color=color, linestyle=style, lw=1.6)
            ax.set_ylim(-.035, 1.055)
            ax.set_yticks([0, .25, .5, .75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", color="#DAE2EA", lw=.7)
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", labelbottom=False)
            ax.text(0, 1.14, spec["title"], transform=ax.transAxes, fontsize=13, fontweight="bold")
            ax.text(0, 1.065, spec["subtitle"], transform=ax.transAxes, fontsize=9.5)
            hist.set_xlim(edges[0], edges[-1])
            hist.set_xticks(np.arange(math.ceil(edges[0]/4)*4, .01, 4))
            hist.yaxis.set_major_locator(MaxNLocator(3, integer=True))
            hist.grid(axis="y", color="#E8ECF0", lw=.5)
            hist.set_axisbelow(True)
            totals = {c: sum(r["n_items"] for r in summaries if r["study"] == study and r["condition"] == c) for c in "AB"}
            hist.text(.02, .88, f"A: {totals['A']:,}   B: {totals['B']:,}", transform=hist.transAxes,
                      fontsize=9, va="top", color="#596B7B")
            hist.set_xlabel("Pre-restudy gold log likelihood (nats/token)\nMore negative = lower likelihood", labelpad=7)
            if col:
                ax.tick_params(labelleft=False); hist.tick_params(labelleft=False)
        top_axes[0].set_ylabel("Recovery probability" if only_failed else "Post-restudy correctness probability", labelpad=9)
        hist_axes[0].set_ylabel("Item–seed\nobservations", labelpad=9, fontsize=10)
        handles = [Line2D([], [], color=COLORS[c], marker=m, ls=s, lw=2, ms=6,
                          mfc=COLORS[c] if c == "A" else "white", label=label)
                   for c, m, s, label in (("A", "o", "-", "Acquired A — taught earlier"),
                                          ("B", "s", "--", "Withheld B — not taught during acquisition"))]
        fig.suptitle("Recovery probability versus pre-restudy gold likelihood" if only_failed else
                     "Post-restudy correctness versus pre-restudy gold likelihood", x=.075, y=.975,
                     ha="left", fontsize=18, fontweight="bold")
        population = "Only items incorrect before restudy" if only_failed else "All assigned target items, including those correct before restudy"
        fig.text(.075, .919, "Llama-3.2-3B · randomized acquisition · DBpedia interference · 8 microbatches / 4 updates", fontsize=11)
        fig.text(.075, .884, population + " · exact first-answer scoring · 7 seeds per experiment", fontsize=10.5, color="#596B7B")
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.067, .858), ncol=2,
                   frameon=False, fontsize=10.5, columnspacing=2.6)
        fig.text(.075, .105, "Points: mean per-seed rate in shared 2-nat bins. Bands: ±1 sample SD across contributing seeds, clipped to 0–100%.", fontsize=9.2, color="#596B7B")
        fig.text(.075, .078, "Small, unconnected markers: fewer than 20 observations or 3 seeds. Bottom panels include every eligible observation.", fontsize=9.2, color="#596B7B")
        fig.text(.075, .051, "Separate recipes: 300 acquisition microbatches (direct), 600 (disjoint); both use 400 interference microbatches. Saved audit replays.", fontsize=9.2, color="#596B7B")
        fig.text(.075, .024, "Descriptive conditioning on a post-acquisition measure—not a causal adjustment or a test of incremental predictive value.", fontsize=9.2, color="#596B7B")
        for extension in ("png", "pdf", "svg"):
            fig.savefig(output.with_suffix("."+extension), dpi=220, facecolor="white")
        plt.close(fig)


def build(results: Path, output: Path):
    rows, sources = [], []
    for study in STUDIES:
        study_rows, study_sources = load_study(results, study)
        rows.extend(study_rows); sources.extend(study_sources)
    output.mkdir(parents=True, exist_ok=True)
    edges = make_edges(rows)
    write_csv(output / "item_outcomes.csv", rows)
    summaries_by_population = {}
    for only_failed, suffix in ((True, ""), (False, "_all_items")):
        seed_rows, summaries, contrasts = summarize_bins(rows, edges, only_failed=only_failed)
        write_csv(output / f"bin_rates_by_seed{suffix}.csv", seed_rows)
        write_csv(output / f"bin_summary{suffix}.csv", summaries)
        write_csv(output / f"within_bin_paired_gaps{suffix}.csv", contrasts)
        render(summaries, edges, output / f"recovery_vs_likelihood{suffix}", only_failed=only_failed)
        summaries_by_population["initially_incorrect" if only_failed else "all_items"] = summaries
    summary = []
    for study in STUDIES:
        for condition in "AB":
            subset = [r for r in rows if r["study"] == study and r["condition"] == condition]
            eligible = [r for r in subset if r["eligible_for_recovery"]]
            rates = [mean(r["post_restudy_correct"] for r in eligible if r["seed"] == s) for s in SEEDS]
            all_rates = [mean(r["post_restudy_correct"] for r in subset if r["seed"] == s) for s in SEEDS]
            summary.append({"study": study, "condition": condition, "n_assigned": len(subset),
                            "n_initially_incorrect": len(eligible), "excluded_already_correct": len(subset)-len(eligible),
                            "recovery_mean": mean(rates), "recovery_sd": stdev(rates),
                            "all_item_recall_mean": mean(all_rates), "all_item_recall_sd": stdev(all_rates)})
    manifest = {
        "script": str(Path(__file__)), "script_sha256": digest(Path(__file__)),
        "sources": sources, "studies": STUDIES, "seeds": SEEDS, "budget_microbatches": 8,
        "optimizer_updates": 4, "bin_edges": edges.tolist(), "summary": summary,
        "x_definition": "Question-conditioned mean log probability of primary gold answer tokens, full vocabulary, no EOS; not probability of any valid answer.",
        "y_definition": "Observed exact-first-answer success after restudy, among pre-restudy failures in the primary figure; average of within-seed bin proportions, not stochastic decoding probability for a fixed item.",
        "uncertainty": "Sample SD across contributing seed-level bin rates (ddof=1), not CI/SE. Empty seed-bin cells are missing, not zero. SD unavailable with one seed.",
        "support_rule": "Thick curves/bands need >=20 item-seed occurrences and >=3 contributing seeds per condition/bin. Other nonempty bins shown as small unconnected points; all counts retained.",
        "weighting": "Equal weight per contributing seed in each bin. Pooled occurrence rates are exported separately, not substituted for seed means.",
        "limits": ["Post-interference likelihood and pre-restudy correctness are affected by acquisition; this is descriptive conditioning, not an adjusted acquisition effect.",
                   "Shared 2-nat bins are coarse, not exact likelihood matching; seed composition can differ across bins and conditions.",
                   "Direct and disjoint panels use different acquisition recipes; their levels do not isolate a restudy-method effect.",
                   "Every prescribed seed is retained, including failed classification or exact recovery seeds.",
                   "These are checkpoint-replay outcomes, not replacements for historical curves.",
                   "The earlier likelihood_matched_randomized.py analysis is not used: it selects observational results and k=256."],
    }
    (output / "provenance.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    write_csv(output / "overall_summary.csv", summary)
    print(json.dumps({"output": str(output), "assigned_item_seed_rows": len(rows), "summary": summary}, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/recoverable_forgetting"))
    parser.add_argument("--output", type=Path, default=Path("research-evaluations/recovery-likelihood-2026-09-17"))
    args = parser.parse_args()
    build(args.results, args.output)


if __name__ == "__main__":
    main()
