from recoverable_forgetting.data.synthfacts import (
    ATTRIBUTES,
    build_entity_splits,
    build_semantic_fact_task,
    semantic_fact_prompt,
)
from recoverable_forgetting.semantic_holdout import prompt_audit, semantic_gain_gap


def test_semantic_views_are_exactly_disjoint_and_answer_preserving():
    splits = build_entity_splits(seed=7, n_per_split=2)
    entities = splits["acquired"]
    acquisition = build_semantic_fact_task(
        "acquisition", entities, "acquisition")
    restoration = build_semantic_fact_task(
        "restoration", entities, "restoration")
    assert len(acquisition.sft_examples) == 2 * len(ATTRIBUTES)
    assert not ({p for p, _ in acquisition.sft_examples}
                & {p for p, _ in acquisition.eval_examples})
    assert not ({p for p, _ in restoration.sft_examples}
                & {p for p, _ in restoration.eval_examples})
    for prompt, gold in acquisition.eval_examples:
        assert acquisition.reward(prompt, gold) == 1.0
        assert restoration.reward(prompt, gold) == 1.0


def test_prompt_audit_covers_all_training_arms():
    splits = build_entity_splits(seed=9, n_per_split=2)
    phase_a = build_semantic_fact_task(
        "phase_a", splits["acquired"] + splits["interference"],
        ("acquisition", "acquisition_alt"))
    eval_tasks = {
        key: build_semantic_fact_task(key, splits[split], "acquisition")
        for key, split in {"A": "acquired", "B": "novice",
                           "C": "interference"}.items()
    }
    restudy = {
        key: build_semantic_fact_task(key, splits[split], "restoration")
        for key, split in {"A": "acquired", "B": "novice",
                           "C": "interference"}.items()
    }
    audit = prompt_audit(phase_a, restudy, eval_tasks)
    assert audit["train_evaluation_exact_overlap"] == 0
    assert audit["phase_a_prompt_count"] == 8 * len(ATTRIBUTES)


def test_semantic_gain_gap_is_difference_in_gains():
    assert semantic_gain_gap(0.7, 0.1, 0.3, 0.1) == 0.4


def test_all_attributes_have_three_different_phrasings():
    for attr in ATTRIBUTES:
        prompts = {
            semantic_fact_prompt("Marlowe Ashcroft", attr, view)
            for view in ("acquisition", "acquisition_alt", "restoration",
                         "evaluation")
        }
        assert len(prompts) == 4
