from types import SimpleNamespace

import pytest
import torch

from recoverable_forgetting.analysis.phase_gate import cost_to_quality, evaluate
from recoverable_forgetting.config import ExperimentConfig
from recoverable_forgetting.phase_diagram import operator_name, result_path
from recoverable_forgetting.training import sft as sft_module
from recoverable_forgetting.training.sft import SFTSession


class _TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 5)
        self.head = torch.nn.Linear(5, 8)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.head(self.embedding(input_ids)))


def _infinite_batch(*args, **kwargs):
    ids = torch.tensor([[1, 2, 3, 4]])
    labels = torch.tensor([[-100, 2, 3, 4]])
    attn = torch.ones_like(ids)
    while True:
        yield ids, labels, attn


def test_sft_session_chunking_preserves_optimizer_trajectory(monkeypatch):
    monkeypatch.setattr(sft_module, "iter_sft_batches", _infinite_batch)
    cfg = SimpleNamespace(
        seq_len=8,
        batch_size=1,
        seed=3,
        lr=1e-3,
        grad_accum=1,
    )
    task = SimpleNamespace(sft_examples=[("x", "y")])
    torch.manual_seed(9)
    once = _TinyLM()
    chunked = _TinyLM()
    chunked.load_state_dict(once.state_dict())
    first = SFTSession(once, None, task, cfg)
    second = SFTSession(chunked, None, task, cfg)
    first.train(4)
    second.train(2)
    second.train(2)
    for a, b in zip(once.parameters(), chunked.parameters()):
        assert torch.allclose(a, b)


def test_revision_and_operator_are_in_phase_result_identity():
    cfg = ExperimentConfig(
        model_name="allenai/OLMo-1B",
        model_revision="step549000-tokens2303B",
        trust_remote_code=True,
        finetune_mode="lora",
        lora_r=256,
        lora_target_modules="all-linear",
        lr=3e-4,
        output_dir="/tmp/phase",
    )
    assert operator_name(cfg) == "lora-r256-all_linear"
    path = str(result_path(cfg, "acquired"))
    assert "step549000_tokens2303b" in path
    assert "lora-r256-all_linear" in path
    assert "lr-3p00e_04" in path


def _result(branch, revision, access, restudy, b_acc=0.30):
    return {
        "status": "complete",
        "branch": branch,
        "operator": "lora-r16-all_linear",
        "config": {
            "model_name": "allenai/OLMo-1B",
            "model_revision": revision,
            "lr": 3e-4,
            "seed": 42,
        },
        "phase_A": {"target_code": {"greedy": 0.9}},
        "recovery": [
            {
                "target_b_acc": 0.3,
                "b_task_acc": b_acc,
                "target_code": {"greedy": access},
                "restudy": [
                    {"k": k, "target_code": {"greedy": value}}
                    for k, value in restudy
                ],
            }
        ],
    }


def test_phase_gate_detects_novice_relative_latent_memory():
    results = []
    for revision in ("early", "late"):
        results.extend(
            [
                _result("acquired", revision, 0.5, [(1, 0.75), (64, 0.9)]),
                _result("novice", revision, 0.0, [(1, 0.1), (64, 0.8)]),
                _result("exposure", revision, 0.0, [(1, 0.1), (64, 0.8)]),
            ]
        )
    summary = evaluate(results)
    assert summary["passed"]
    assert summary["n_latent_cells"] == 2
    assert summary["geo_mean_savings"] == pytest.approx(64.0)


def test_cost_to_quality_handles_immediate_and_censored():
    row = {
        "target_code": {"greedy": 0.2},
        "restudy": [{"k": 4, "target_code": {"greedy": 0.6}}],
    }
    assert cost_to_quality(row, 0.5) == (4.0, False)
    assert cost_to_quality(row, 0.8) == (None, True)
    row["target_code"]["greedy"] = 0.9
    assert cost_to_quality(row, 0.8) == (0.0, False)
