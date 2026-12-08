import pytest

from recoverable_forgetting.codebook_memory import (
    CONTROL_CODES,
    TARGET_CODES,
    build_codebook_bundle,
    code_verifier,
)
from recoverable_forgetting.analysis.codebook_gate import cost_to_target


NAMES = [
    "Company", "School", "Artist", "Athlete", "Politician", "Transportation",
    "Building", "Nature", "Village", "Animal", "Plant", "Album", "Film", "Book",
]


def _rows(prefix, n):
    return [(f"{prefix} text {i}", i % len(NAMES)) for i in range(n)]


def test_code_verifier_uses_standalone_codes():
    verify_a = code_verifier("A", TARGET_CODES)
    assert verify_a("A")
    assert verify_a("The answer is A.")
    assert not verify_a("The category is B.")
    assert not verify_a("An animal")  # must not match the letter inside prose


def test_codebook_bundle_is_disjoint_and_controls_hide_target_mapping():
    train, hidden = _rows("train", 28), _rows("hidden", 28)
    bundle = build_codebook_bundle(train, hidden, NAMES)
    assert len(bundle["target"].sft_examples) == len(train)
    assert len(bundle["target"].eval_examples) == len(hidden)
    assert not ({p for p, _ in bundle["target"].sft_examples}
                & {p for p, _ in bundle["target"].eval_examples})
    # Exposure uses the target alphabet but a deranged class mapping.
    target_golds = [g for _, g in bundle["target"].sft_examples]
    exposure_golds = [g for _, g in bundle["exposure"].sft_examples]
    assert all(a != b for a, b in zip(target_golds, exposure_golds))
    # Novice learns a disjoint, equally sized one-character codebook.
    novice_golds = {g.strip() for _, g in bundle["novice"].sft_examples}
    assert novice_golds <= set(CONTROL_CODES)
    assert novice_golds.isdisjoint(TARGET_CODES)


def test_cost_to_target_and_censoring():
    result = {
        "post_B": {"target_code": {"greedy": 0.1}},
        "restudy": [
            {"k": 1, "target_code": {"greedy": 0.2}},
            {"k": 4, "target_code": {"greedy": 0.7}},
            {"k": 16, "target_code": {"greedy": 0.9}},
        ],
    }
    assert cost_to_target(result, 0.8) == 16
    assert cost_to_target(result, 0.95) is None
    result["post_B"]["target_code"]["greedy"] = 0.85
    assert cost_to_target(result, 0.8) == 0

