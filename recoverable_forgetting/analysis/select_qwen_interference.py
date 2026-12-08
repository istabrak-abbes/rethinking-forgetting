"""Select the least aggressive Qwen interference setting that reaches eviction.

The calibration gate is intentionally fixed before reading the two candidate
endpoints.  A candidate must preserve phase-A acquisition, retain DBpedia
accuracy, and reduce both acquired factorial sets to at most 0.10 greedy recall.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple


def assess(path: Path, max_recall: float = 0.10,
           min_phase_a: float = 0.85,
           min_b_accuracy: float = 0.90) -> Dict:
    run = json.loads(path.read_text())
    if run.get("status") != "interference_only":
        raise ValueError(f"not a completed calibration artifact: {path}")
    steps = int(run["config"]["n_train_steps"])
    post_a = run["post_A"]
    post_b = run["post_B"]
    a0 = float(post_a["acquired_A"]["greedy"])
    c0 = float(post_a["acquired_C"]["greedy"])
    a = float(post_b["acquired_A"]["greedy"])
    c = float(post_b["acquired_C"]["greedy"])
    b_acc = float(run["b_task_acc"])
    eligible = (min(a0, c0) >= min_phase_a
                and max(a, c) <= max_recall
                and b_acc >= min_b_accuracy)
    return {
        "path": str(path),
        "steps": steps,
        "phase_a_min_acquired_recall": min(a0, c0),
        "post_b_max_acquired_recall": max(a, c),
        "post_b_A": a,
        "post_b_C": c,
        "b_task_accuracy": b_acc,
        "eligible": eligible,
    }


def select(paths: Iterable[Path]) -> Tuple[int, Dict]:
    candidates = [assess(path) for path in paths]
    eligible = sorted((row for row in candidates if row["eligible"]),
                      key=lambda row: row["steps"])
    if not eligible:
        summary = {"gate": "failed", "candidates": candidates}
        raise RuntimeError(json.dumps(summary, indent=2))
    selected = eligible[0]
    return int(selected["steps"]), {
        "gate": "passed",
        "selected_steps": int(selected["steps"]),
        "selection_rule": "least steps satisfying all prespecified gates",
        "thresholds": {
            "max_post_b_A_or_C_recall": 0.10,
            "min_phase_a_A_and_C_recall": 0.85,
            "min_b_task_accuracy": 0.90,
        },
        "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        steps, summary = select(args.paths)
    except RuntimeError as exc:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(str(exc) + "\n")
        raise SystemExit("No calibration passed the prespecified gate")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(steps)


if __name__ == "__main__":
    main()
