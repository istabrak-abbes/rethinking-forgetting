import json

import pytest

from recoverable_forgetting.data.realknow import (
    SYNTAX_PROMPT_FNS,
    alternate_qa_prompt,
    build_prompted_qa_task,
)
from recoverable_forgetting.realknow_memory import (
    interaction_contrast,
    normalized_token_edit_distance,
    restorer_acquisition_effect,
)
from recoverable_forgetting.analysis.realknow_transfer import summarize


def test_interaction_contrast_is_difference_in_differences():
    assert interaction_contrast(0.8, 0.5, 0.4, 0.3) == pytest.approx(0.2)


def test_interface_only_recovery_has_zero_interaction():
    # Equal direct-vs-disjoint gains for acquired and novice targets cancel.
    assert interaction_contrast(0.7, 0.5, 0.4, 0.2) == pytest.approx(0.0)


def test_restorer_acquisition_effect_is_difference_in_differences():
    assert restorer_acquisition_effect(0.8, 0.1, 0.4, 0.2) == pytest.approx(0.5)


def test_equal_target_gaps_have_zero_restorer_acquisition_effect():
    assert restorer_acquisition_effect(0.8, 0.3, 0.6, 0.1) == pytest.approx(0.0)


def test_alternate_prompt_changes_surface_but_preserves_question():
    question = "Who designed the Eiffel Tower?"
    prompt = alternate_qa_prompt(question)
    assert question in prompt
    assert prompt != f"Q: {question} A:"


def test_syntax_sweep_formats_preserve_question_and_are_distinct():
    question = "Who designed the Eiffel Tower?"
    prompts = {name: fn(question) for name, fn in SYNTAX_PROMPT_FNS.items()}
    assert len(set(prompts.values())) == len(prompts)
    assert all(question in prompt for prompt in prompts.values())


def test_prompted_task_scores_its_own_interface():
    items = [{"id": "x", "question": "Capital of France?",
              "answers": ["Paris"]}]
    task = build_prompted_qa_task("json", items, SYNTAX_PROMPT_FNS["json"])
    prompt = task.eval_examples[0][0]
    assert prompt.startswith('{"question"')
    assert task.reward(prompt, " Paris\n") == 1.0


def test_normalized_token_edit_distance():
    assert normalized_token_edit_distance([], []) == 0.0
    assert normalized_token_edit_distance([1, 2], [1, 2]) == 0.0
    assert normalized_token_edit_distance([1, 2], [1, 3]) == pytest.approx(0.5)


def test_transfer_summary_computes_restorer_difference_in_differences(tmp_path):
    for seed, shift in ((1, 0.0), (2, 0.1)):
        row = {
            "k": 8,
            "acquired_direct": 0.8 + shift,
            "withheld_direct": 0.2,
            "acquired_after_acquired_restorer": 0.7 + shift,
            "withheld_after_acquired_restorer": 0.1,
            "acquired_after_withheld_restorer": 0.4 + shift,
            "withheld_after_withheld_restorer": 0.2,
            "acquired_after_cross_format_restorer": 0.6 + shift,
            "withheld_after_cross_format_restorer": 0.1,
        }
        run = {"design": "restorer_acquisition_transfer",
               "config": {"seed": seed}, "restudy": [row]}
        (tmp_path / f"seed{seed}.json").write_text(json.dumps(run))
    result = summarize(tmp_path, n_boot=100, bootstrap_seed=3)
    assert result["budgets"]["8"]["restorer_acquisition_effect"]["mean"] \
        == pytest.approx(0.4)
