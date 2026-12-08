"""Summarize the randomized acquisition x restudy factorial experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Sequence

import numpy as np


def _mean_ci(values: np.ndarray, rng: np.random.Generator,
             n_boot: int) -> Dict[str, object]:
    draws = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"mean": float(values.mean()), "ci95": [float(lo), float(hi)],
            "per_seed": values.tolist()}


def summarize(directory: Path, n_boot: int = 100_000,
              bootstrap_seed: int = 20260823) -> Dict[str, object]:
    runs = [json.loads(path.read_text()) for path in sorted(directory.glob("*.json"))]
    runs = [run for run in runs if run.get("design") == "randomized_interaction"]
    if not runs:
        raise FileNotFoundError(f"no interaction results in {directory}")
    seeds = [int(run["config"]["seed"]) for run in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds in {directory}: {seeds}")
    budgets = [int(row["k"]) for row in runs[0]["restudy"]]
    if any([int(row["k"]) for row in run["restudy"]] != budgets for run in runs):
        raise ValueError("restudy budgets differ across seeds")

    rng = np.random.default_rng(bootstrap_seed)
    curves: Dict[str, object] = {}
    for j, budget in enumerate(budgets):
        a = np.asarray([run["restudy"][j]["acquired_direct"] for run in runs])
        ad = np.asarray([run["restudy"][j]["acquired_disjoint"] for run in runs])
        b = np.asarray([run["restudy"][j]["novice_direct"] for run in runs])
        bd = np.asarray([run["restudy"][j]["novice_disjoint"] for run in runs])
        curves[str(budget)] = {
            "acquired_direct": _mean_ci(a, rng, n_boot),
            "acquired_disjoint": _mean_ci(ad, rng, n_boot),
            "novice_direct": _mean_ci(b, rng, n_boot),
            "novice_disjoint": _mean_ci(bd, rng, n_boot),
            "direct_acquisition_advantage": _mean_ci(a - b, rng, n_boot),
            "disjoint_acquisition_advantage": _mean_ci(ad - bd, rng, n_boot),
            "acquisition_by_restudy_interaction": _mean_ci(
                (a - ad) - (b - bd), rng, n_boot),
        }

    def stage_mean(stage: str, key: str) -> float:
        return float(np.mean([run[stage][key]["greedy"] for run in runs]))

    return {
        "n_seeds": len(runs),
        "seeds": seeds,
        "bootstrap": {"unit": "seed", "replicates": n_boot,
                      "seed": bootstrap_seed, "interval": "percentile_95"},
        "diagnostics": {
            "post_A_acquired_A": stage_mean("post_A", "acquired_A"),
            "post_A_novice_B": stage_mean("post_A", "novice_B"),
            "post_A_acquired_C": stage_mean("post_A", "acquired_C"),
            "post_B_acquired_A": stage_mean("post_B", "acquired_A"),
            "post_B_novice_B": stage_mean("post_B", "novice_B"),
            "post_B_acquired_C": stage_mean("post_B", "acquired_C"),
            "b_task_accuracy": float(np.mean([run["b_task_acc"] for run in runs])),
        },
        "budgets": curves,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=100_000)
    args = parser.parse_args(argv)
    summary = summarize(args.results, args.bootstrap_replicates)
    text = json.dumps(summary, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
        print(f"summary -> {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
