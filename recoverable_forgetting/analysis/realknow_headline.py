"""Reproduce the headline hierarchical bootstrap from per-item result JSONs.

The bootstrap resamples seeds and, within each sampled seed, independently
resamples acquired and novice items. The same item draws are used across budgets
so the resulting recovery curves retain their within-item dependence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Sequence

import numpy as np


HEADLINE_SEEDS = (42, 43, 44, 46, 47, 48, 49, 50, 51)


def _load_branch(directory: Path, branch: str, seed: int) -> dict:
    paths = list(directory.glob(f"*__realknow_{branch}_seed{seed}.json"))
    if len(paths) != 1:
        raise FileNotFoundError(
            f"expected one {branch} result for seed {seed} in {directory}, got {paths}")
    run = json.loads(paths[0].read_text())
    if run.get("branch") != branch or int(run["config"]["seed"]) != seed:
        raise ValueError(f"result metadata does not match filename: {paths[0]}")
    return run


def summarize(directory: Path, seeds: Sequence[int] = HEADLINE_SEEDS,
              n_boot: int = 100_000, bootstrap_seed: int = 20260823,
              batch_size: int = 500) -> Dict[str, object]:
    paired = [(_load_branch(directory, "acquired", seed),
               _load_branch(directory, "novice", seed)) for seed in seeds]
    budgets = [int(row["k"]) for row in paired[0][0]["restudy"]]
    for acquired, novice in paired:
        if ([int(row["k"]) for row in acquired["restudy"]] != budgets
                or [int(row["k"]) for row in novice["restudy"]] != budgets):
            raise ValueError("restudy budgets differ across branches or seeds")

    def item_matrix(branch_index: int) -> np.ndarray:
        values = []
        for pair in paired:
            rows = pair[branch_index]["restudy"]
            values.append([[float(x) for x in row["target_code"]["per_item"]]
                           for row in rows])
        matrix = np.asarray(values, dtype=np.float32)
        if matrix.ndim != 3 or matrix.shape[2] == 0:
            raise ValueError("per-item outcomes must form seed x budget x item array")
        return matrix

    acquired_items = item_matrix(0)
    novice_items = item_matrix(1)
    if acquired_items.shape != novice_items.shape:
        raise ValueError(
            f"paired item arrays differ in shape: {acquired_items.shape} vs "
            f"{novice_items.shape}")
    n_seeds, n_budgets, n_items = acquired_items.shape
    rng = np.random.default_rng(bootstrap_seed)
    draws = np.empty((n_boot, n_budgets), dtype=np.float32)
    offset = 0
    while offset < n_boot:
        size = min(batch_size, n_boot - offset)
        sampled_seeds = rng.integers(0, n_seeds, size=(size, n_seeds))
        acquired_mean = np.zeros((size, n_budgets), dtype=np.float32)
        novice_mean = np.zeros_like(acquired_mean)
        for position in range(n_seeds):
            source = sampled_seeds[:, position]
            a_indices = rng.integers(0, n_items, size=(size, 1, n_items))
            n_indices = rng.integers(0, n_items, size=(size, 1, n_items))
            acquired_mean += np.take_along_axis(
                acquired_items[source], a_indices, axis=2).mean(axis=2)
            novice_mean += np.take_along_axis(
                novice_items[source], n_indices, axis=2).mean(axis=2)
        draws[offset:offset + size] = (acquired_mean - novice_mean) / n_seeds
        offset += size

    observed = acquired_items.mean(axis=(0, 2)) - novice_items.mean(axis=(0, 2))
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    by_budget = {}
    for j, budget in enumerate(budgets):
        per_seed = (acquired_items[:, j].mean(axis=1)
                    - novice_items[:, j].mean(axis=1))
        by_budget[str(budget)] = {
            "mean": float(observed[j]),
            "ci95": [float(lo[j]), float(hi[j])],
            "per_seed": per_seed.astype(float).tolist(),
        }
    return {
        "n_seeds": n_seeds,
        "seeds": list(seeds),
        "n_items_per_branch_per_seed": n_items,
        "bootstrap": {
            "unit": "hierarchical: seeds, then items within seed",
            "replicates": n_boot,
            "seed": bootstrap_seed,
            "interval": "percentile_95",
        },
        "savings_by_budget": by_budget,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260823)
    args = parser.parse_args(argv)
    summary = summarize(args.results, n_boot=args.bootstrap_replicates,
                        bootstrap_seed=args.bootstrap_seed)
    text = json.dumps(summary, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
        print(f"summary -> {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
