"""End-to-end orchestration for one experiment-grid cell.

    load base  ->  fine-tune (method)  ->  measure deploy / retemp  ->  metrics

Writes a single JSON result keyed by the config slug.  Idempotent at the SLURM
level (the submitter skips cells whose JSON already exists).

Default fine-tune mode is LoRA so the base policy is recovered for free by
disabling the adapter -- one model in memory, feasible up to ~7-8B.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, Tuple

from .config import ExperimentConfig
from .data.probes import load_probes
from .data.tasks import load_task
from .decode import AdapterDisabledWrapper, ModelWrapper
from .probe_eval import EvalEngine
from .training import build_method

logger = logging.getLogger("recoverable_forgetting")


def _seed_everything(seed: int):
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_models(
    cfg: ExperimentConfig,
    *,
    separate_full_base: bool = True,
) -> Tuple[ModelWrapper, ModelWrapper, object, object]:
    """Return ``(base_wrapper, ft_wrapper, trainable_model, tokenizer)``.

    ``separate_full_base=False`` is for staged experiments that evaluate the
    untouched model before training and no longer need a live base reference.
    It avoids holding two full models on GPU during full fine-tuning.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    load_kwargs = {}
    if cfg.model_revision:
        load_kwargs["revision"] = cfg.model_revision
    if cfg.trust_remote_code:
        load_kwargs["trust_remote_code"] = True
    tok = AutoTokenizer.from_pretrained(cfg.model_name, **load_kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = getattr(torch, cfg.dtype)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, torch_dtype=dtype, attn_implementation=cfg.attn_impl,
        **load_kwargs,
    ).to(device)

    if cfg.finetune_mode == "lora":
        from peft import LoraConfig, get_peft_model

        lcfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lcfg)
        ft_wrapper = ModelWrapper(cfg.model_name, model=model, tokenizer=tok, device=device)
        base_wrapper = AdapterDisabledWrapper(ft_wrapper)
        ft_wrapper.gen_batch_size = base_wrapper.gen_batch_size = cfg.gen_batch_size
        return base_wrapper, ft_wrapper, model, tok

    # full fine-tuning: a fresh base instance provides acc_base in the ordinary
    # pipeline. Controlled staged experiments can evaluate before training and
    # share the wrapper to keep only one full model resident.
    ft_wrapper = ModelWrapper(cfg.model_name, model=model, tokenizer=tok, device=device)
    if not separate_full_base:
        ft_wrapper.gen_batch_size = cfg.gen_batch_size
        return ft_wrapper, ft_wrapper, model, tok
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, torch_dtype=dtype, attn_implementation=cfg.attn_impl,
        **load_kwargs,
    ).to(device)
    base_wrapper = ModelWrapper(cfg.model_name, model=base_model, tokenizer=tok, device=device)
    ft_wrapper.gen_batch_size = base_wrapper.gen_batch_size = cfg.gen_batch_size
    return base_wrapper, ft_wrapper, model, tok


def _eval_new_task(ft_wrapper, task, cfg, n_eval: int = 128) -> float:
    """Greedy new-task accuracy on a held-out slice (verifier reward)."""
    import numpy as np

    evals = task.eval_examples[:n_eval]
    if not evals:
        return float("nan")
    correct = []
    for prompt, _gold in evals:
        gen = ft_wrapper.generate(prompt, temperature=0.0, n=1,
                                  max_new_tokens=cfg.max_new_tokens)
        correct.append(task.reward(prompt, gen[0] if gen else ""))
    return float(np.mean(correct))


def output_path(cfg: ExperimentConfig) -> Path:
    return Path(cfg.output_dir) / f"{cfg.slug}.json"


def run_experiment(cfg: ExperimentConfig, force: bool = False) -> Dict:
    out_path = output_path(cfg)
    if out_path.exists() and not force:
        logger.info("SKIP (exists): %s", out_path)
        return json.loads(out_path.read_text())

    t0 = time.time()
    _seed_everything(cfg.seed)
    logger.info("Experiment %s | model=%s method=%s task=%s",
                cfg.name, cfg.model_name, cfg.method, cfg.task)

    wandb_run = _init_wandb(cfg)

    probes = []
    for p in cfg.probes:
        probes.extend(load_probes(p, n=cfg.n_probe_examples, seed=cfg.seed))
    task = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)

    base_wrapper, ft_wrapper, trainable, tok = build_models(cfg)

    from . import checkpoint as ckpt
    ck = ckpt.ckpt_dir(cfg)
    if cfg.resume and ckpt.has_checkpoint(ck):
        ckpt.load_into(trainable, ck)
        train_metrics = {"method": cfg.method, "resumed_from": ck}
        logger.info("Resumed adapter from %s (skipping training)", ck)
    else:
        trainer = build_method(cfg)
        train_metrics = trainer.fit(trainable, tok, task)
        logger.info("Fine-tune done: %s",
                    {k: v for k, v in train_metrics.items() if not k.endswith("_history")})
        if cfg.checkpoint:
            ckpt.save(trainable, ck)
            logger.info("Saved adapter -> %s", ck)
    _wandb_log_training(wandb_run, train_metrics)

    # new-task accuracy (for matched-plasticity / the cure Pareto): greedy-decode a
    # held-out slice of the task eval set and score with its verifier reward.
    result_new_task_acc = _eval_new_task(ft_wrapper, task, cfg)

    engine = EvalEngine(cfg)
    result = engine.evaluate(base_wrapper, ft_wrapper, probes)
    # keep per-step histories out of the (otherwise small) result JSON
    train_metrics = {k: v for k, v in train_metrics.items() if not k.endswith("_history")}
    result["train_metrics"] = train_metrics
    result["new_task_acc"] = result_new_task_acc
    result["param_count"] = int(sum(p.numel() for p in base_wrapper.model.parameters()))
    result["wall_time_sec"] = time.time() - t0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("Wrote %s", out_path)
    _log_headline(result)
    _wandb_log_result(wandb_run, result)
    if wandb_run is not None:
        wandb_run.finish()
    return result


# --------------------------------------------------------------------------
# wandb (optional; defaults to offline so it works on no-internet nodes)
# --------------------------------------------------------------------------
def _init_wandb(cfg: ExperimentConfig):
    if cfg.wandb_mode == "disabled":
        return None
    try:
        import wandb
    except Exception:
        logger.warning("wandb not installed; skipping logging")
        return None
    return wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        name=cfg.slug.replace("/", "__"),
        group=f"{cfg.model_name.split('/')[-1]}_{cfg.task}",
        tags=[cfg.method, cfg.task, *cfg.wandb_tags],
        config=cfg.to_dict(),
        mode=cfg.wandb_mode,
        reinit=True,
    )


def _wandb_log_training(run, train_metrics):
    if run is None:
        return
    import wandb

    for i, l in enumerate(train_metrics.get("loss_history", [])):
        wandb.log({"train/loss": l, "train/step": i})
    for i, r in enumerate(train_metrics.get("reward_history", [])):
        wandb.log({"train/reward": r, "train/rollout": i})


def _wandb_log_result(run, result):
    if run is None:
        return
    import wandb

    summary = {
        "global_T": result.get("global_T"),
        "support_pf": result.get("support_pf"),
        "n_kept": result.get("n_kept"),
        "n_base_correct": result.get("n_base_correct"),
        "wall_time_sec": result.get("wall_time_sec"),
    }
    fak = result.get("forget_at_k")
    if fak:
        summary["permanent_eviction"] = fak.get("permanent_eviction")
        summary["auc_forget"] = fak.get("auc_forget")
        for k, fv in zip(fak["ks"], fak["forget_at_k"]):
            wandb.log({"k": int(k), "forget_at_k": fv})
    # PF/rho/total vs decode budget, per recovery mode
    for N, modes in result.get("budgets", {}).items():
        for mode, agg in modes.items():
            if not agg:
                continue
            wandb.log({
                "budget_N": int(N),
                f"{mode}/PF": agg.get("permanent_forgetting_rate"),
                f"{mode}/rho": agg.get("rho"),
                f"{mode}/total_forgetting": agg.get("total_forgetting"),
            })
    run.summary.update({k: v for k, v in summary.items() if v is not None})


def _log_headline(result: Dict):
    try:
        b0 = result["budgets"][min(result["budgets"])]
        g = b0["global_test"] if b0.get("global_test", {}).get("n") else b0["global"]
        logger.info(
            "HEADLINE  total=%.3f  PF=%.3f  rho=%.2f  (T*=%.2f, support_PF=%.2f)",
            g["total_forgetting"], g["permanent_forgetting_rate"], g["rho"],
            result["global_T"], result["support_pf"],
        )
    except Exception:
        pass
