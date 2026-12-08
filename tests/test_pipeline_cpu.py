"""CPU integration tests: exercise the full real-model wiring on a tiny,
in-process model (no download, no GPU).  A real fine-tune at scale runs via
SLURM; these guard the plumbing -- ModelWrapper scoring, the EvalEngine
decomposition, the LoRA base-view trick, and that each trainer steps.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from recoverable_forgetting.config import ExperimentConfig
from recoverable_forgetting.data.probes import ProbeItem
from recoverable_forgetting.decode import AdapterDisabledWrapper, ModelWrapper
from recoverable_forgetting.probe_eval import EvalEngine

_TOK = "Qwen/Qwen3-0.6B"  # cached; only the tokenizer is used


def _tiny_model_and_tok():
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(_TOK)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(_TOK)
    cfg.num_hidden_layers = 2
    cfg.hidden_size = 64
    cfg.intermediate_size = 128
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    if hasattr(cfg, "head_dim"):
        cfg.head_dim = 16
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    model.eval()
    return model, tok


def _mc_probes(n=6):
    items = []
    for i in range(n):
        items.append(
            ProbeItem(
                prompt=f"Q: pick A or B (item {i}).\nAnswer:",
                choices=[" A", " B"],
                answer_idx=i % 2,
                meta={"probe": "toy_mc"},
            )
        )
    return items


@pytest.fixture(scope="module")
def tiny():
    return _tiny_model_and_tok()


def test_modelwrapper_score(tiny):
    model, tok = tiny
    w = ModelWrapper(_TOK, model=model, tokenizer=tok, device="cpu", topk=64)
    s = w.score("Q: hello\nAnswer:", " A")
    assert s.n_tokens >= 1
    # temperature-scaled seq log-lik is finite and softens toward 0 as T->inf
    assert s.seq_loglik(1.0) <= 0.0
    assert s.avg_loglik(100.0) > s.avg_loglik(1.0) or s.n_tokens == 0


def test_eval_engine_decomposition_keys(tiny):
    model, tok = tiny
    w = ModelWrapper(_TOK, model=model, tokenizer=tok, device="cpu", topk=64)
    cfg = ExperimentConfig(
        decode_budgets=[1, 10],
        temperature_grid=[0.5, 1.0, 1.5, 2.0],
        calib_fraction=0.5,
        filter_base_correct=False,  # base==ft random model: keep all probes
    )
    engine = EvalEngine(cfg)
    out = engine.evaluate(w, w, _mc_probes(8))  # base == ft

    assert "global_T" in out and out["global_T"] > 0
    assert set(out["budgets"]) == {1, 10}
    for N in (1, 10):
        for mode in ("oracle", "global"):
            agg = out["budgets"][N][mode]
            # identity: permanent + soft == total (within fp tolerance)
            tot = agg["total_forgetting"]
            perm = agg["permanent_forgetting_rate"]
            soft = agg["soft_forgetting"]
            assert abs((perm + soft) - tot) < 1e-6
    assert set(out["pf_curve"]) == {"oracle", "global", "global_test"}
    # base == ft -> essentially no forgetting
    assert abs(out["budgets"][1]["global"]["total_forgetting"]) < 1e-3


def test_open_generation_path(tiny):
    """open_generation routes letter-MC probes through sample+verify (the path
    that can see eviction), not closed-set softmax."""
    from recoverable_forgetting.data.probes import ProbeItem

    model, tok = tiny
    w = ModelWrapper(_TOK, model=model, tokenizer=tok, device="cpu", topk=64)
    probes = [
        ProbeItem(prompt=f"Q{i}: choose.\nAnswer:", choices=[" A", " B", " C", " D"],
                  answer_idx=i % 4, open_extract="letter", meta={"probe": "toy"})
        for i in range(4)
    ]
    cfg = ExperimentConfig(
        decode_budgets=[1, 10], temperature_grid=[0.5, 1.0, 2.0],
        calib_fraction=0.5, filter_base_correct=False,
        open_generation=True, eval_samples_per_probe=2, open_max_new_tokens=4,
    )
    engine = EvalEngine(cfg)
    # confirm the eval path is generative for these probes
    assert engine._eval_path(probes[0]) == "gen"
    out = engine.evaluate(w, w, probes)
    assert out["support_pf"] is not None
    assert set(out["budgets"]) == {1, 10}


def test_generation_drops_decoder_only_token_type_ids(tiny):
    """Segment IDs emitted by some tokenizers must not reach causal generate."""
    model, tok = tiny
    original_names = list(tok.model_input_names)
    try:
        if "token_type_ids" not in tok.model_input_names:
            tok.model_input_names = [*tok.model_input_names, "token_type_ids"]
        encoded = tok("Q: hello\nAnswer:", return_tensors="pt")
        assert "token_type_ids" in encoded
        w = ModelWrapper(_TOK, model=model, tokenizer=tok, device="cpu", topk=64)
        out = w.generate("Q: hello\nAnswer:", temperature=0.0, n=1,
                         max_new_tokens=2)
        assert len(out) == 1
    finally:
        tok.model_input_names = original_names


def test_lora_base_view(tiny):
    peft = pytest.importorskip("peft")
    model, tok = tiny
    from peft import LoraConfig, get_peft_model

    pmodel = get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    )
    ft = ModelWrapper(_TOK, model=pmodel, tokenizer=tok, device="cpu", topk=64)
    base = AdapterDisabledWrapper(ft)
    # LoRA B is zero-initialised -> adapter is a no-op -> base == ft exactly
    s_ft = ft.score("Q: x\nAnswer:", " A").seq_loglik(1.0)
    s_base = base.score("Q: x\nAnswer:", " A").seq_loglik(1.0)
    assert s_ft == pytest.approx(s_base, abs=1e-4)


def test_sft_trainer_steps(tiny):
    from recoverable_forgetting.data.tasks import load_task
    from recoverable_forgetting.training import build_method

    model, tok = tiny
    cfg = ExperimentConfig(
        method="sft", n_train_steps=2, batch_size=2, seq_len=64,
        finetune_mode="full",
    )
    task = load_task("synthetic_math", n=8, seed=0)
    m = build_method(cfg).fit(model, tok, task)
    assert m["steps"] == 2
    assert m["final_loss"] is not None and m["final_loss"] == m["final_loss"]  # not NaN


def test_forgetting_predictor(tiny):
    """The predictor produces a finite F_hat per probe in LoRA space, and its
    correlation helper is well-formed. (Predictive *accuracy* is a GPU/real-model
    result; here we lock the plumbing and the sign convention.)"""
    peft = pytest.importorskip("peft")
    import numpy as np
    from peft import LoraConfig, get_peft_model

    from recoverable_forgetting.predict import (
        ForgettingPredictor, TrainPoint, correlations,
    )

    model, tok = tiny
    pmodel = get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                          task_type="CAUSAL_LM"))
    pred = ForgettingPredictor(pmodel, tok, device="cpu", proj_dim=4096, seed=0)
    probe_prompts = ["Q: a\nAnswer:", "Q: b\nAnswer:", "Q: c\nAnswer:"]
    probe_golds = [" A", " B", " C"]
    train = [TrainPoint("Compute 2+2.\nA:", " 4", 1.0),
             TrainPoint("Compute 3+5.\nA:", " 8", 1.0)]
    Fhat = pred.predict(probe_prompts, probe_golds, train)
    assert Fhat.shape == (3,)
    assert np.all(np.isfinite(Fhat))

    # correlation helper: perfectly ranked -> spearman 1
    c = correlations(np.array([1.0, 2.0, 3.0]), np.array([0.5, 0.9, 2.0]))
    assert c["spearman"] == pytest.approx(1.0)


def test_grpo_trainer_steps(tiny):
    from recoverable_forgetting.data.tasks import load_task
    from recoverable_forgetting.training import build_method

    model, tok = tiny
    cfg = ExperimentConfig(
        method="grpo", n_train_steps=1, batch_size=2,
        method_kwargs={"group_size": 2, "rl_max_new_tokens": 4},
        finetune_mode="full",
    )
    task = load_task("synthetic_math", n=8, seed=0)
    m = build_method(cfg).fit(model, tok, task)
    assert m["steps"] == 1
    assert "mean_reward" in m
