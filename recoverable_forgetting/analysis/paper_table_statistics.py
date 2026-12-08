"""Reproduce table means and sample SDs from paired seed-level outcomes.

Static ICLR table contract: exact lookup, mean +/- sample SD (ddof=1), with
seed counts in captions. Compute differences within each seed before taking
the SD; never infer a difference's SD from marginal branch SDs or a CI.
Confidence intervals remain in the saved analyses and inferential discussion;
descriptive result summaries and figure annotations use mean +/- sample SD.
The historical post-interference matching reanalysis has no persisted matched
seed outcomes; leave its SD unreported rather than substitute unmatched data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .realknow_figure import PRETRAINED_SEEDS, RANDOMIZED_SEEDS, _load_branches, _load_interaction
from .semantic_holdout_figure import EXPECTED_SEEDS, _load_runs


def describe(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("sample SD requires at least two finite seed outcomes")
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "n": len(x), "per_seed": x.tolist()}


def latex_cell(stat):
    # Keep a nonzero SD visible instead of printing misleading zero variability.
    precision = 2
    while 0 < stat['sd'] < .5 * 10 ** (-precision):
        precision += 1
    return rf"${stat['mean']:.{precision}f}\pm{stat['sd']:.{precision}f}$"


def branch_statistics(root, family, seeds):
    runs = _load_branches(root / family / "realknow_memory", seeds)
    fields = {"drop": [], "final8": [], "final16": [], "gain8": []}
    for seed in seeds:
        a, b = runs[seed]["acquired"], runs[seed]["novice"]
        a0, b0 = a["post_B"]["target_code"]["greedy"], b["post_B"]["target_code"]["greedy"]
        gaps = {}
        for k in (8, 16):
            gaps[k] = (next(r["target_code"]["greedy"] for r in a["restudy"] if r["k"] == k)
                       - next(r["target_code"]["greedy"] for r in b["restudy"] if r["k"] == k))
            fields[f"final{k}"].append(gaps[k])
        fields["drop"].append(a["post_A"]["target_code"]["greedy"] - a0)
        fields["gain8"].append(gaps[8] - (a0-b0))
    return {"family": family, "seeds": list(seeds),
            **{key: describe(values) for key, values in fields.items()}}


def summarize(root):
    controls = {}
    for label, family, seeds in (
        ("headline", "realknow_llama3b", PRETRAINED_SEEDS),
        ("initial_likelihood", "realknow_llama3b_learn", (1, 2, 42)),
        ("scrambled", "realknow_llama3b_scramble", (42, 43, 44)),
        ("reliable", "realknow_llama3b_reliable", (42, 43, 44)),
        ("paraphrase", "realknow_llama3b_paraphrase", (42, 43, 44)),
        ("randomized", "realknow_llama3b_randomized", RANDOMIZED_SEEDS),
        ("full", "realknow_fullft_llama3b", (1, 2, 42)),
    ):
        controls[label] = branch_statistics(root, family, seeds)
    for prefix, family in (("factorial", "realknow_llama3b_interaction"),
                           ("qwen", "realknow_qwen1p7b_interaction_strong_b800")):
        runs = _load_interaction(root / family / "realknow_interaction", RANDOMIZED_SEEDS)
        for arm in ("direct", "disjoint"):
            gaps, gains = [], []
            for seed in RANDOMIZED_SEEDS:
                run = runs[seed]
                row = next(row for row in run["restudy"] if row["k"] == 8)
                gap = row[f"acquired_{arm}"] - row[f"novice_{arm}"]
                baseline = run["post_B"]["acquired_A"]["greedy"] - run["post_B"]["novice_B"]["greedy"]
                gaps.append(gap); gains.append(gap-baseline)
            controls[f"{prefix}_{arm}"] = {"family": family, "seeds": list(RANDOMIZED_SEEDS),
                                          "final8": describe(gaps), "gain8": describe(gains)}
    semantic = _load_runs(root / "semantic_holdout_llama3b/semantic_holdout")
    gaps, gains = [], []
    for seed in EXPECTED_SEEDS:
        run = semantic[seed]
        row = next(row for row in run["restudy"] if row["steps"] == 8)
        gap = row["acquired_after_C"] - row["withheld_after_C"]
        gaps.append(gap)
        gains.append(gap - (run["post_B"]["A"]["greedy"] - run["post_B"]["B"]["greedy"]))
    controls["semantic"] = {"family": "semantic_holdout_llama3b", "seeds": list(EXPECTED_SEEDS),
                            "final8": describe(gaps), "gain8": describe(gains)}
    models = {}
    for family in ("llama1b", "llama3b", "llama8b_v2", "qwen1p7b", "qwen4b",
                   "fullft_llama1b", "fullft_llama3b"):
        seeds = PRETRAINED_SEEDS if family == "llama3b" else (1, 2, 42)
        models[family] = branch_statistics(root, f"realknow_{family}", seeds)
    return {"sd_definition": "sample standard deviation across paired seed outcomes; ddof=1",
            "controls": controls, "models": models,
            "post_interference_matched": {"mean_approx": .39, "sd": None,
                "reason": "matched per-seed reanalysis outcomes not persisted"}}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/recoverable_forgetting"))
    parser.add_argument("--output", type=Path, default=Path("paper_iclr2027/table_statistics.json"))
    args = parser.parse_args()
    statistics = summarize(args.results)
    args.output.write_text(json.dumps(statistics, indent=2) + "\n")
    for section in ("controls", "models"):
        for name, row in statistics[section].items():
            fields = ("final8", "gain8") if section == "controls" else ("drop", "final8", "final16", "gain8")
            print(section, name, " & ".join(latex_cell(row[f]) for f in fields))


if __name__ == "__main__":
    main()
