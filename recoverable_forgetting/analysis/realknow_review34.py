"""Reproduce the model-replication and controlled-syntax paper statistics.

The script consumes only released per-seed JSON artifacts. Intervals are
percentile bootstraps over the seven independent checkpoints (seeds), matching
the aggregation level of the randomized factorial design.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

SEEDS = (42, 43, 44, 46, 47, 48, 49)


def _load(directory: Path, design: str) -> List[Dict]:
    runs = []
    for path in sorted(directory.glob("*.json")):
        run = json.loads(path.read_text())
        if run.get("design") == design and run.get("config", {}).get("seed") in SEEDS:
            runs.append(run)
    found = {run["config"]["seed"] for run in runs}
    missing = sorted(set(SEEDS) - found)
    if missing:
        raise FileNotFoundError(f"missing {design} seeds in {directory}: {missing}")
    return sorted(runs, key=lambda run: run["config"]["seed"])


def _bootstrap(values: Iterable[float], rng: np.random.Generator,
               n_boot: int) -> Dict[str, float]:
    x = np.asarray(list(values), dtype=float)
    draws = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "sd": float(x.std(ddof=1)), "n": int(len(x))}


def summarize_qwen(runs: List[Dict], rng: np.random.Generator,
                   n_boot: int) -> Dict:
    out: Dict = {
        "post_A": {}, "post_B": {},
        "b_task_acc": _bootstrap((r["b_task_acc"] for r in runs), rng, n_boot),
        "budgets": {},
    }
    for phase, keys in {
        "post_A": ("acquired_A", "novice_B", "acquired_C"),
        "post_B": ("acquired_A", "novice_B", "acquired_C"),
    }.items():
        for key in keys:
            out[phase][key] = _bootstrap(
                (r[phase][key]["greedy"] for r in runs), rng, n_boot)
    for k in (2, 4, 8, 16, 32, 64, 128, 256):
        rows = [next(row for row in r["restudy"] if row["k"] == k) for r in runs]
        post_b = [(r["post_B"]["acquired_A"]["greedy"],
                   r["post_B"]["novice_B"]["greedy"]) for r in runs]
        out["budgets"][str(k)] = {
            "direct_gap": _bootstrap(
                (row["acquired_direct"] - row["novice_direct"] for row in rows),
                rng, n_boot),
            "disjoint_gap": _bootstrap(
                (row["acquired_disjoint"] - row["novice_disjoint"] for row in rows),
                rng, n_boot),
            "direct_gain_gap": _bootstrap(
                ((row["acquired_direct"] - a0)
                 - (row["novice_direct"] - b0)
                 for row, (a0, b0) in zip(rows, post_b)), rng, n_boot),
            "disjoint_gain_gap": _bootstrap(
                ((row["acquired_disjoint"] - a0)
                 - (row["novice_disjoint"] - b0)
                 for row, (a0, b0) in zip(rows, post_b)), rng, n_boot),
            "interaction": _bootstrap((row["interaction"] for row in rows),
                                      rng, n_boot),
        }
    return out


def summarize_syntax(runs: List[Dict], rng: np.random.Generator,
                     n_boot: int) -> Dict:
    formats = list(runs[0]["syntax_alignment"])
    out: Dict = {"formats": {}, "paired_vs_canonical": {}}
    for name in formats:
        align = [r["syntax_alignment"][name] for r in runs]
        out["formats"][name] = {
            "token_edit": _bootstrap(
                (row["mean_normalized_token_edit"] for row in align), rng, n_boot),
            "gradient_cosine_to_canonical_C": _bootstrap(
                (row["gradient_cosine_to_canonical_C"] for row in align), rng, n_boot),
            "budgets": {},
        }
        for k in (2, 8, 32, 128):
            rows = [next(row for row in r["restudy"]
                         if row["format"] == name and row["k"] == k) for r in runs]
            out["formats"][name]["budgets"][str(k)] = {
                "acquired_gap": _bootstrap((row["acquired_gap"] for row in rows),
                                           rng, n_boot),
                "restorer_training_format": _bootstrap(
                    (row["restorer_recall_training_format"] for row in rows),
                    rng, n_boot),
                "restorer_canonical": _bootstrap(
                    (row["restorer_recall_canonical"] for row in rows), rng, n_boot),
            }
    for k in (2, 8, 32, 128):
        canonical = {
            r["config"]["seed"]: next(row for row in r["restudy"]
                                        if row["format"] == "canonical" and row["k"] == k)
            for r in runs
        }
        out["paired_vs_canonical"][str(k)] = {}
        for name in formats[1:]:
            diffs = []
            for r in runs:
                row = next(row for row in r["restudy"]
                           if row["format"] == name and row["k"] == k)
                diffs.append(row["acquired_target_A"]
                             - canonical[r["config"]["seed"]]["acquired_target_A"])
            out["paired_vs_canonical"][str(k)][name] = _bootstrap(diffs, rng, n_boot)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path,
                        default=Path("results/recoverable_forgetting"))
    parser.add_argument("--qwen-dir", type=Path,
                        help="Override the Qwen interaction result directory")
    parser.add_argument("--syntax-dir", type=Path,
                        help="Override the Llama syntax result directory")
    parser.add_argument("--n-boot", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    qwen_dir = (args.qwen_dir or
                args.results_root / "realknow_qwen1p7b_interaction"
                / "realknow_interaction")
    syntax_dir = (args.syntax_dir or
                  args.results_root / "realknow_llama3b_interaction"
                  / "realknow_syntax")
    qwen = _load(qwen_dir, "randomized_interaction")
    syntax = _load(syntax_dir, "controlled_syntax_gradient_sweep")
    result = {
        "seeds": list(SEEDS), "bootstrap_seed": args.seed,
        "n_boot": args.n_boot,
        "qwen_factorial": summarize_qwen(qwen, rng, args.n_boot),
        "llama_syntax": summarize_syntax(syntax, rng, args.n_boot),
    }
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
