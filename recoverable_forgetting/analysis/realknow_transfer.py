"""Summarize the acquired-vs-withheld disjoint-restorer transfer experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Sequence

import numpy as np


def _mean_ci(values: np.ndarray, rng: np.random.Generator,
             n_boot: int) -> Dict[str, object]:
    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    draws = values[indices].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"mean": float(values.mean()), "ci95": [float(lo), float(hi)],
            "per_seed": values.astype(float).tolist()}


def summarize(directory: Path, n_boot: int = 100_000,
              bootstrap_seed: int = 20260823) -> Dict[str, object]:
    runs = [json.loads(path.read_text()) for path in sorted(directory.glob("*.json"))]
    runs = [run for run in runs
            if run.get("design") == "restorer_acquisition_transfer"]
    if not runs:
        raise FileNotFoundError(f"no transfer results in {directory}")
    seeds = [int(run["config"]["seed"]) for run in runs]
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"duplicate seeds in {directory}: {seeds}")
    budgets = [int(row["k"]) for row in runs[0]["restudy"]]
    if any([int(row["k"]) for row in run["restudy"]] != budgets for run in runs):
        raise ValueError("restudy budgets differ across seeds")

    rng = np.random.default_rng(bootstrap_seed)
    curves: Dict[str, object] = {}
    for j, budget in enumerate(budgets):
        def values(key: str) -> np.ndarray:
            return np.asarray([run["restudy"][j][key] for run in runs], dtype=float)

        a_direct = values("acquired_direct")
        b_direct = values("withheld_direct")
        a_c = values("acquired_after_acquired_restorer")
        b_c = values("withheld_after_acquired_restorer")
        a_d = values("acquired_after_withheld_restorer")
        b_d = values("withheld_after_withheld_restorer")
        a_alt = values("acquired_after_cross_format_restorer")
        b_alt = values("withheld_after_cross_format_restorer")
        curves[str(budget)] = {
            "direct_acquisition_gap": _mean_ci(a_direct - b_direct, rng, n_boot),
            "acquired_restorer_gap": _mean_ci(a_c - b_c, rng, n_boot),
            "withheld_restorer_gap": _mean_ci(a_d - b_d, rng, n_boot),
            "restorer_acquisition_effect": _mean_ci(
                (a_c - b_c) - (a_d - b_d), rng, n_boot),
            "cross_format_acquired_restorer_gap": _mean_ci(
                a_alt - b_alt, rng, n_boot),
            "cross_format_loss": _mean_ci(
                (a_c - b_c) - (a_alt - b_alt), rng, n_boot),
        }
    return {
        "n_seeds": len(runs),
        "seeds": seeds,
        "bootstrap": {"unit": "seed", "replicates": n_boot,
                      "seed": bootstrap_seed, "interval": "percentile_95"},
        "estimands": {
            "restorer_acquisition_effect":
                "(A after acquired C - B after acquired C) - "
                "(A after withheld D - B after withheld D)",
            "cross_format_loss":
                "canonical acquired-restorer gap - alternate-format acquired-restorer gap",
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
