import json

import pytest

from recoverable_forgetting.restorer_factorial import (
    ASSIGNMENTS, BUDGETS, FORMATS, SEEDS, blocked_split, contrast, summarize,
)
from recoverable_forgetting.persistence_diagnostic import digest


def test_blocked_randomization_and_counterbalance():
    items = [{"id": str(i)} for i in range(80)]
    lengths = [i % 2 + 1 for i in range(80)]
    groups = blocked_split(items, lengths, seed=120, size=15)
    assert groups == blocked_split(items, lengths, seed=120, size=15)
    assert groups != blocked_split(items, lengths, seed=121, size=15)
    assert len({x["id"] for g in groups.values() for x in g}) == 60
    for block in zip(*groups.values()):
        assert len({lengths[int(x["id"])] for x in block}) == 1
    for target, novice, restorer, withheld in ASSIGNMENTS.values():
        assert len({target, novice, restorer, withheld}) == 4
    assert ASSIGNMENTS["AC"] == tuple(ASSIGNMENTS["BD"][i] for i in (1, 0, 3, 2))


def test_too_few_blocks_fails_instead_of_unmatched_fallback():
    with pytest.raises(ValueError, match="complete answer-length blocks"):
        blocked_split([{"id": str(i)} for i in range(8)], list(range(8)), 120, 1)


def test_factorial_contrasts():
    values = dict(zip([f"{h}/{f}" for h in ("acquired", "withheld") for f in FORMATS], [.8, .5, .4, .3]))
    result = contrast(values)
    assert result == pytest.approx({"history": .3, "format": -.2, "interaction": -.2})


def test_incomplete_summary_has_no_aggregate(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"runs": [{"output": str(tmp_path / "absent.json"), "config": {"seed": 120}}]}))
    result = summarize(path)
    assert result["status"] == "incomplete"
    assert result["missing_seeds"] == [120]
    assert "aggregate" not in result


def test_counterbalanced_assignments_are_not_independent_seeds(tmp_path):
    manifest = tmp_path / "manifest.json"
    entries = [{"output": str(tmp_path / f"seed{s}.json"), "config": {"seed": s}} for s in SEEDS]
    manifest.write_text(json.dumps({"runs": entries}))
    for i, entry in enumerate(entries):
        assignments = {}
        for j, (name, (target, novice, _, _)) in enumerate(ASSIGNMENTS.items()):
            cells = {}
            for history in ("acquired", "withheld"):
                for fmt in FORMATS:
                    for budget in BUDGETS:
                        # Two correlated assignments differ by .2; average first.
                        value = .1 * i + .2 * j + (.1 if history == "acquired" else 0)
                        cells[f"{history}/{fmt}/{budget}"] = {"evaluation": {
                            target: {"means": {"strict_first_line": value}},
                            novice: {"means": {"strict_first_line": 0.}}}}
            assignments[name] = {"cells": cells}
        from pathlib import Path
        Path(entry["output"]).write_text(json.dumps({"status": "complete", "seed": SEEDS[i],
            "manifest_sha256": digest(manifest), "assignments": assignments}))
    result = summarize(manifest)
    assert len(result["per_seed"]) == 10  # five seeds, two budgets
    primary = result["aggregate"]["8"]["acquired/canonical"]
    assert primary["mean"] == pytest.approx(.4)
    assert primary["sd"] == pytest.approx((.025) ** .5)
