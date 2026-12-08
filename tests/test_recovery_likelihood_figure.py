import copy
import hashlib
from pathlib import Path

import numpy as np
import pytest

from recoverable_forgetting.analysis.recovery_likelihood_figure import (
    SEEDS, assign_bin, join_outcomes, load_study, make_edges, summarize_bins,
)

ROOT = Path(__file__).resolve().parents[1] / "results/recoverable_forgetting"


def item(index, prompt, score):
    return {"item_index": index, "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "gold_variants": ["answer"], "score": score}


def test_explicit_identity_join_accepts_reordered_endpoint():
    before = [item(0, "q0", 0), item(1, "q1", 0)]
    after = [item(1, "q1", 1), item(0, "q0", 0)]
    joined = join_outcomes(before, after)
    assert [row[2]["score"] for row in joined] == [0, 1]


def test_changed_gold_and_duplicates_rejected():
    before = [item(0, "q0", 0)]
    changed = copy.deepcopy(before)
    changed[0]["gold_variants"] = ["different"]
    with pytest.raises(ValueError, match="identities differ"):
        join_outcomes(before, changed)
    with pytest.raises(ValueError, match="duplicate item"):
        join_outcomes(before + before, before)


def test_bin_boundaries_and_full_tail_coverage():
    rows = [{"pre_restudy_loglik_nats_per_token": x} for x in (-33.9, -2, 0)]
    edges = make_edges(rows)
    assert edges[0] == -34 and edges[-1] == 0
    assert assign_bin(-34, edges) == 0
    assert assign_bin(-2, edges) == len(edges)-2
    assert assign_bin(0, edges) == len(edges)-2
    with pytest.raises(ValueError):
        assign_bin(-35, edges)
    with pytest.raises(ValueError):
        make_edges(rows, 0)


def test_equal_seed_weighting_missing_is_not_zero_and_failure_filter():
    def row(seed, outcome, eligible=1):
        return {"study": "direct", "condition": "A", "seed": seed,
                "pre_restudy_loglik_nats_per_token": -1.,
                "post_restudy_correct": outcome, "eligible_for_recovery": eligible}
    rows = [row(42, 1)] + [row(43, 0) for _ in range(9)] + [row(44, 1, 0)]
    per_seed, bins, _ = summarize_bins(rows, np.array([-4., -2., 0.]))
    last = next(r for r in bins if r["study"] == "direct" and r["condition"] == "A" and r["bin_id"] == 1)
    assert last["mean_seed_probability"] == .5
    assert last["pooled_item_probability"] == .1
    assert last["sd_seed_probability"] == pytest.approx(2**-.5)
    assert last["n_seeds"] == 2 and last["n_items"] == 10
    empty = next(r for r in bins if r["study"] == "direct" and r["condition"] == "A" and r["bin_id"] == 0)
    assert empty["mean_seed_probability"] is None
    assert empty["sd_seed_probability"] is None
    _, all_bins, _ = summarize_bins(rows, np.array([-4., -2., 0.]), only_failed=False)
    assert sum(r["n_items"] for r in all_bins) == 11


@pytest.mark.parametrize("study,excluded,gap", [("direct", 36, .7352380952380952),
                                                ("disjoint", 43, .579047619047619)])
def test_actual_audit_grain_budget_and_recall(study, excluded, gap):
    rows, sources = load_study(ROOT, study)
    assert len(rows) == 2100 and len(sources) == 7
    assert {r["seed"] for r in rows} == set(SEEDS)
    assert {r["budget_microbatches"] for r in rows} == {8}
    assert sum(not r["eligible_for_recovery"] for r in rows) == excluded
    a = [r["post_restudy_correct"] for r in rows if r["condition"] == "A"]
    b = [r["post_restudy_correct"] for r in rows if r["condition"] == "B"]
    assert np.mean(a)-np.mean(b) == pytest.approx(gap)
    assert len({(r["seed"], r["condition"], r["item_index"]) for r in rows}) == 2100
    if study == "disjoint":
        assert {r["restudy_arm"] for r in rows} == {"C"}
        assert all(r["post_restudy_correct"] == 0 for r in rows if r["seed"] == 47)
