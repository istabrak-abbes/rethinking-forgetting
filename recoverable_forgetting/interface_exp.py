"""Causal answer-interface experiments (strategy §9).

``run_recode``  — train the SAME semantic task through one of four answer
interfaces (cfg.task = dbpedia_if_*), interfere with a second task, then
measure apparent forgetting (exact open generation) vs. cued semantic
accuracy and best-of-16 reach.  If apparent forgetting moves several-fold
across interfaces while cued accuracy stays stable, interface binding — not
knowledge loss — is what interference breaks.

``run_alias``  — the gradient-coherence manipulation: the standard eviction
pipeline (probes + recovery suite) on dbpedia_alias{m}, plus the cross-example
gradient coherence C_g = ||sum_i g_i||^2 / (n * sum_i ||g_i||^2) measured at
initialization, appended to the run JSON.  Across m in {1,2,4,8}, coherence
should fall and (per the mechanism) the probe eviction floor with it.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from pathlib import Path
from typing import Dict

import numpy as np

from .config import ExperimentConfig
from .data.tasks import load_task
from .pipeline import (_eval_new_task, _seed_everything, build_models,
                       output_path, run_experiment)
from .training.base import METHODS

logger = logging.getLogger("recoverable_forgetting.interface")

_CUE = "\n(Answer with exactly one of the listed category codes.)"


def _eval_task(ft_w, task, cfg, n_items: int = 256, n_best: int = 16,
               cued: bool = False) -> Dict:
    greedy, reach = [], []
    for prompt, _gold in task.eval_examples[:n_items]:
        q = prompt + (_CUE if cued else "")
        g = ft_w.generate(q, temperature=0.0, n=1,
                          max_new_tokens=cfg.open_max_new_tokens)
        greedy.append(bool(g) and task.reward(prompt, g[0]) > 0)
        if n_best > 1:
            s = ft_w.generate(q, temperature=1.0, n=n_best,
                              max_new_tokens=cfg.open_max_new_tokens, top_p=1.0)
            reach.append(any(task.reward(prompt, c) > 0 for c in s))
    out = {"greedy": float(np.mean(greedy)), "n": len(greedy)}
    if reach:
        out["reach"] = float(np.mean(reach))
        out["n_best"] = n_best
    return out


def run_recode(cfg: ExperimentConfig, force: bool = False) -> Dict:
    out_path = (Path(cfg.output_dir) / "recode"
                / f"{cfg.slug.replace('/', '__')}.json")
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    t0 = time.time()
    _seed_everything(cfg.seed)
    kw = cfg.method_kwargs or {}
    a_steps = int(kw.get("rc_a_steps", 600))
    interfere = str(kw.get("rc_interfere", "gsm8k"))

    task_a = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    task_b = load_task(interfere, n=cfg.n_train_examples, seed=cfg.seed)
    base_w, ft_w, trainable, tok = build_models(cfg)

    def _train(task, steps):
        sub = dataclasses.replace(cfg, n_train_steps=steps, method="sft",
                                  method_kwargs={})
        return METHODS.get("sft")(sub).fit(trainable, tok, task)

    res: Dict = {"config": cfg.to_dict(), "interface": cfg.task,
                 "interfere": interfere,
                 "code_tokens": [len(tok(g)["input_ids"])
                                 for _, g in task_a.eval_examples[:14]]}
    tm = _train(task_a, a_steps)
    res["phase1_final_loss"] = tm.get("final_loss")
    res["post_A"] = _eval_task(ft_w, task_a, cfg)
    logger.info("[%s] post-A greedy=%.3f", cfg.task, res["post_A"]["greedy"])

    tm2 = _train(task_b, cfg.n_train_steps)
    res["phase2_final_loss"] = tm2.get("final_loss")
    res["b_task_acc"] = _eval_new_task(ft_w, task_b, cfg)
    res["post_B"] = {
        "open": _eval_task(ft_w, task_a, cfg),
        "cued": _eval_task(ft_w, task_a, cfg, n_best=1, cued=True),
    }
    res["apparent_forgetting"] = res["post_A"]["greedy"] - res["post_B"]["open"]["greedy"]
    res["wall_time_sec"] = time.time() - t0
    logger.info("[%s] post-B open=%.3f reach16=%.3f cued=%.3f (drop %.3f)",
                cfg.task, res["post_B"]["open"]["greedy"],
                res["post_B"]["open"].get("reach", float("nan")),
                res["post_B"]["cued"]["greedy"], res["apparent_forgetting"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    return res


def grad_coherence(trainable, tok, task, cfg, n: int = 32) -> Dict:
    """C_g = ||sum g_i||^2 / (n * sum ||g_i||^2) over per-example gradients of
    the trainable (LoRA) parameters, CE on label positions only."""
    import torch
    import torch.nn.functional as F

    device = next(trainable.parameters()).device
    params = [p for p in trainable.parameters() if p.requires_grad]
    was_training = trainable.training
    trainable.train()
    g_sum = None
    sq_sum, used = 0.0, 0
    for prompt, comp in task.sft_examples[:n]:
        p_ids = tok(prompt, add_special_tokens=True).input_ids
        c_ids = tok(comp, add_special_tokens=False).input_ids
        ids = torch.tensor([(p_ids + c_ids)[: cfg.seq_len]], device=device)
        labels = torch.tensor([([-100] * len(p_ids) + c_ids)[: cfg.seq_len]],
                              device=device)
        logits = trainable(input_ids=ids).logits
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                               labels[:, 1:].reshape(-1), ignore_index=-100)
        trainable.zero_grad(set_to_none=True)
        loss.backward()
        vec = torch.cat([p.grad.detach().reshape(-1).float()
                         for p in params if p.grad is not None])
        g_sum = vec if g_sum is None else g_sum + vec
        sq_sum += float(vec.pow(2).sum())
        used += 1
    trainable.zero_grad(set_to_none=True)
    if not was_training:
        trainable.eval()
    if not used or sq_sum == 0:
        return {"coherence": None, "n": used}
    return {"coherence": float(g_sum.pow(2).sum()) / (used * sq_sum), "n": used}


def run_alias(cfg: ExperimentConfig, force: bool = False) -> Dict:
    """Coherence at init, then the standard eviction pipeline; both persisted."""
    task = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    base_w, ft_w, trainable, tok = build_models(cfg)
    coh = grad_coherence(trainable, tok, task, cfg,
                         n=int((cfg.method_kwargs or {}).get("coherence_n", 32)))
    logger.info("[%s] init gradient coherence C_g = %s (n=%s)",
                cfg.task, coh["coherence"], coh["n"])
    del base_w, ft_w, trainable, tok
    import gc, torch
    gc.collect(); torch.cuda.empty_cache()

    run_experiment(cfg, force=force)
    p = output_path(cfg)
    d = json.loads(p.read_text())
    d["grad_coherence_init"] = coh
    p.write_text(json.dumps(d, indent=2))
    return d
