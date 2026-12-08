"""Aggregate the three preregistered Phase-B learnability pilot cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def evaluate(paths: list[Path]) -> dict:
    cells = []
    for path in paths:
        result = json.loads(path.read_text())
        confirmation = result.get("confirmation") or {}
        generation = confirmation.get("generation") or {}
        cells.append(
            {
                "path": str(path),
                "status": result.get("status"),
                "passed": bool(result.get("passed")),
                "operator": result.get("operator"),
                "steps": result.get("steps"),
                "confirm_n": confirmation.get("n"),
                "confirm_exact": generation.get("exact_accuracy"),
                "confirm_digit_similarity": generation.get("digit_similarity"),
            }
        )
    return {
        "passed": bool(cells) and all(
            cell["status"] == "complete" and cell["passed"] for cell in cells
        ),
        "n_cells": len(cells),
        "n_passed": sum(cell["passed"] for cell in cells),
        "cells": cells,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected", type=int, default=3)
    args = parser.parse_args(argv)

    paths = sorted(Path(args.root).glob("**/seed42.json"))
    if len(paths) != args.expected:
        summary = {
            "passed": False,
            "error": f"expected {args.expected} cells, found {len(paths)}",
            "paths": [str(path) for path in paths],
        }
    else:
        summary = evaluate(paths)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(
        f"B-LEARNABILITY GATE: {summary.get('n_passed', 0)}/"
        f"{summary.get('n_cells', len(paths))} passed -> "
        f"{'GO' if summary['passed'] else 'REDESIGN B'}"
    )
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

