from types import SimpleNamespace

import pytest

from recoverable_forgetting.analysis.b_learnability_gate import evaluate
from recoverable_forgetting.b_learnability import (
    carry_count,
    digit_similarity,
    evaluate_split,
    generation_metrics,
    result_path,
)
from recoverable_forgetting.config import ExperimentConfig
from recoverable_forgetting.data.tasks import _extract_answer
from recoverable_forgetting.training._batching import iter_sft_batches


def test_digit_similarity_is_normalized_edit_similarity():
    assert digit_similarity(1234, 1234) == 1.0
    assert digit_similarity(1234, 1235) == pytest.approx(0.75)
    assert digit_similarity(None, 1234) == 0.0


def test_explicit_answer_marker_wins_over_later_runaway_numbers():
    text = (
        "Step 1: 619+857=1476. Step 2: 1476+554=2030. "
        "Answer: 2030. Answer: 2030+554=2584."
    )
    assert _extract_answer(text) == 2030


def test_carry_count_for_three_addends():
    assert carry_count("Q: Compute 100 + 200 + 300.\nA:") == 0
    assert carry_count("Q: Compute 999 + 999 + 999.\nA:") == 3
    assert carry_count("not arithmetic") is None


def test_generation_metric_uses_explicit_answer_marker():
    class Wrapper:
        def generate(self, *args, **kwargs):
            return ["Step 1: ok. Answer: 600. Continued: 999"]

    metrics = generation_metrics(
        Wrapper(),
        [("Q: Compute 100 + 200 + 300.\nA:", "600")],
        ExperimentConfig(max_new_tokens=16),
    )
    assert metrics["exact_accuracy"] == 1.0


def test_sft_batch_appends_eos_to_the_supervised_completion():
    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 9

        def __call__(self, text, add_special_tokens):
            return SimpleNamespace(
                input_ids=[1] if add_special_tokens else [2, 3]
            )

    _, labels, _ = next(
        iter_sft_batches(
            [("prompt", "completion")],
            Tokenizer(),
            seq_len=8,
            batch_size=1,
            device="cpu",
            seed=0,
        )
    )
    assert labels.tolist() == [[-100, 2, 3, 9]]


def test_result_path_contains_operator_revision_and_lr():
    cfg = ExperimentConfig(
        model_name="allenai/OLMo-1B",
        model_revision="step549000-tokens2303B",
        finetune_mode="lora",
        lora_r=16,
        lora_target_modules="all-linear",
        lr=3e-4,
        output_dir="/tmp/pilot",
    )
    path = str(result_path(cfg))
    assert "step549000_tokens2303b" in path
    assert "lora-r16-all_linear" in path
    assert "lr-3p00e_04" in path


def test_gate_requires_every_cell_to_pass(tmp_path):
    paths = []
    for index, passed in enumerate((True, True, False)):
        path = tmp_path / f"{index}.json"
        path.write_text(
            __import__("json").dumps(
                {
                    "status": "complete",
                    "passed": passed,
                    "operator": f"op-{index}",
                    "steps": 100,
                    "confirmation": {
                        "n": 512,
                        "generation": {
                            "exact_accuracy": 0.4 if passed else 0.0,
                            "digit_similarity": 0.8,
                        },
                    },
                }
            )
        )
        paths.append(path)
    summary = evaluate(paths)
    assert not summary["passed"]
    assert summary["n_passed"] == 2


def test_split_evaluation_requires_paired_teacher_targets():
    with pytest.raises(ValueError, match="must be paired"):
        evaluate_split(
            model=None,
            tokenizer=None,
            wrapper=None,
            generation_examples=[("prompt", "1")],
            teacher_examples=[],
            cfg=ExperimentConfig(),
        )
