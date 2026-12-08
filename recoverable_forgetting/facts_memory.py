"""Counterfactual memory for learned fictional facts.

The natural-language analogue of ``codebook_memory``.  Instead of binding
DBpedia semantics to an arbitrary A..N code, each branch learns genuine
closed-book *facts* about fictional entities (profession / home city /
instrument / pet), queried in natural language::

    Q: What is Marlowe Ashcroft's instrument? A: violin

Two branches share the same interference task but differ in what they acquired:

* acquired: studies the target fact set A in phase A.
* novice:   studies a disjoint, isomorphic fact set B in phase A and never sees
            set A (its set-A recall stays at the never-taught floor ~0).

After a shared phase-B interference task on a third disjoint fact set C, every
branch restudies set A with identical nested data subsets and a fresh optimizer,
tracing how cheaply each recovers the set-A binding.  The acquired branch, if
its facts were merely made inaccessible rather than erased, should relearn set A
far cheaper than the novice learns it from scratch (counterfactual savings).

The result JSON deliberately reuses the ``codebook_memory`` key NAMES
(``post_A.target_code.greedy`` = set-A recall, ``post_B.target_code`` with a
best-of-N ``reach``, ``restudy[].k`` / ``restudy[].target_code.greedy``,
``b_task_acc``) so ``analysis/codebook_savings.py`` reads it with minimal change.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import ExperimentConfig
from .data.synthfacts import ATTRIBUTES, load_synthfacts_bundle
from .data.tasks import NewTask, load_task
from .pipeline import _eval_new_task, _seed_everything, build_models
from .training.base import METHODS

logger = logging.getLogger("recoverable_forgetting.facts_memory")

BRANCHES = ("acquired", "novice")


def _eval_open(model, task: NewTask, cfg: ExperimentConfig, n_best: int = 1) -> Dict:
    """Greedy (and optional best-of-N) factual recall on the task's eval set."""
    greedy, reach = [], []
    for prompt, _ in task.eval_examples:
        out = model.generate(prompt, temperature=0.0, n=1,
                             max_new_tokens=cfg.open_max_new_tokens)
        greedy.append(bool(out) and task.reward(prompt, out[0]) > 0)
        if n_best > 1:
            samples = model.generate(prompt, temperature=1.0, n=n_best,
                                     max_new_tokens=cfg.open_max_new_tokens,
                                     top_p=1.0)
            reach.append(any(task.reward(prompt, sample) > 0 for sample in samples))
    result = {"greedy": float(np.mean(greedy)), "n": len(greedy),
              "per_item": [bool(g) for g in greedy]}
    if reach:
        result.update(reach=float(np.mean(reach)), n_best=n_best)
    return result


def _train(model, tokenizer, task: NewTask, cfg: ExperimentConfig,
           steps: int, seed: int, method: str = "sft",
           method_kwargs: Dict | None = None) -> Dict:
    sub = dataclasses.replace(cfg, n_train_steps=steps, seed=seed,
                              method=method, method_kwargs=method_kwargs or {})
    return METHODS.get(method)(sub).fit(model, tokenizer, task)


def result_path(cfg: ExperimentConfig, branch: str) -> Path:
    model = cfg.model_name.split("/")[-1].lower()
    return (Path(cfg.output_dir) / "facts_memory" /
            f"{model}__synthfacts_to_{cfg.task}_{branch}_seed{cfg.seed}.json")


def run_facts_memory(cfg: ExperimentConfig, branch: str,
                     force: bool = False) -> Dict:
    if branch not in BRANCHES:
        raise ValueError(branch)
    out_path = result_path(cfg, branch)
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    t0 = time.time()
    _seed_everything(cfg.seed)
    kw = cfg.method_kwargs or {}
    a_steps = int(kw.get("cm_a_steps", 400))
    stop_after_a = bool(kw.get("cm_stop_after_a", False))
    min_acquisition = float(kw.get("cm_min_acquisition", 0.85))
    post_b_samples = int(kw.get("cm_post_b_samples", 16))
    budgets = [int(k) for k in kw.get("cm_restudy_budgets", [1, 4, 16, 64, 128])]
    restudy_epochs = int(kw.get("cm_restudy_epochs", 8))
    max_restudy_steps = int(kw.get("cm_restudy_max_steps", 128))
    # Interference (phase B) method: "sft" (default, the eviction-prone update)
    # or "grpo" (the on-policy update predicted to preserve support). Phase-A
    # acquisition and the restudy recovery operator always stay SFT so the only
    # thing that varies across arms is the *interference* geometry.
    b_method = str(kw.get("cm_b_method", "sft"))
    b_method_kwargs = dict(kw.get("cm_b_method_kwargs", {}))

    bundle = load_synthfacts_bundle(cfg.seed)
    phase1 = bundle[branch]
    target_task = bundle["acquired"]
    base, ft, trainable, tokenizer = build_models(cfg)

    result: Dict = {
        "config": cfg.to_dict(),
        "branch": branch,
        "b_method": b_method,
        "attributes": list(ATTRIBUTES),
        "split": {
            "acquired": len(bundle["acquired"].eval_examples),
            "novice": len(bundle["novice"].eval_examples),
            "interference": len(bundle["interference"].eval_examples),
        },
        "base": {"target_code": _eval_open(base, target_task, cfg)},
    }

    tm1 = _train(trainable, tokenizer, phase1, cfg, a_steps, cfg.seed)
    own_code = _eval_open(ft, phase1, cfg)
    # target_code = recall on the *acquired* fact set A. For acquired this equals
    # own_code; for novice it is set-A recall on facts it never studied (~0).
    target_code = own_code if branch == "acquired" else \
        _eval_open(ft, target_task, cfg)
    result["phase1_final_loss"] = tm1.get("final_loss")
    result["post_A"] = {"own_code": own_code, "target_code": target_code}
    logger.info("[%s] post-A own-recall=%.3f setA-recall=%.3f",
                branch, own_code["greedy"], target_code["greedy"])

    if stop_after_a:
        result["status"] = "acquisition_only"
        result["wall_time_sec"] = time.time() - t0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        return result
    if own_code["greedy"] < min_acquisition:
        raise SystemExit(
            f"invalid phase-A acquisition for {branch}: {own_code['greedy']:.3f} "
            f"< {min_acquisition:.3f}"
        )

    task_b = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    b_target = kw.get("cm_b_target_acc")
    if b_target is not None:
        # Accuracy-calipered interference: train phase B in chunks and stop at
        # the first checkpoint reaching the target B-accuracy, so every branch
        # lands at matched interference difficulty. Weights accumulate across
        # chunks (same model); only the optimizer resets per chunk, identically
        # for all branches, so the comparison stays fair.
        b_target = float(b_target)
        chunk = int(kw.get("cm_b_eval_every", 150))
        b_max = int(kw.get("cm_b_max_steps", cfg.n_train_steps))
        done, b_acc, final_loss = 0, 0.0, None
        while done < b_max:
            step = min(chunk, b_max - done)
            tm2 = _train(trainable, tokenizer, task_b, cfg, step, cfg.seed + done,
                         method=b_method, method_kwargs=b_method_kwargs)
            final_loss = tm2.get("final_loss")
            done += step
            b_acc = _eval_new_task(ft, task_b, cfg)
            logger.info("[%s] interference step=%d b_acc=%.3f (target %.2f)",
                        branch, done, b_acc, b_target)
            if b_acc >= b_target:
                break
        result["phase2_final_loss"] = final_loss
        result["b_steps"] = done
        result["b_task_acc"] = b_acc
    else:
        tm2 = _train(trainable, tokenizer, task_b, cfg, cfg.n_train_steps, cfg.seed,
                     method=b_method, method_kwargs=b_method_kwargs)
        result["phase2_final_loss"] = tm2.get("final_loss")
        result["b_task_acc"] = _eval_new_task(ft, task_b, cfg)
    result["post_B"] = {
        "target_code": _eval_open(ft, target_task, cfg, n_best=post_b_samples),
    }
    logger.info("[%s] B=%.3f post-B setA=%.3f reach%d=%.3f",
                branch, result["b_task_acc"],
                result["post_B"]["target_code"]["greedy"], post_b_samples,
                result["post_B"]["target_code"].get("reach", float("nan")))

    # Eviction-depth probe: stop after interference to read code_drop without
    # paying for the restudy recovery curve. Used to find an interference recipe
    # that actually evicts the acquired facts (code_drop >= target) before
    # committing the full acquired/novice grid.
    if bool(kw.get("cm_stop_after_b", False)):
        result["code_drop"] = (result["post_A"]["target_code"]["greedy"]
                               - result["post_B"]["target_code"]["greedy"])
        result["status"] = "interference_only"
        result["wall_time_sec"] = time.time() - t0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        logger.info("[%s] stop_after_b: code_drop=%.3f", branch, result["code_drop"])
        return result

    from . import checkpoint as ckpt
    post_b_dir = ckpt.ckpt_dir(cfg, f"facts_{branch}_postB")
    ckpt.save(trainable, post_b_dir)

    # Relearning-STEPS-to-threshold savings (Ebbinghaus savings). Unlike the
    # codebook -- whose A..N mapping is a generalizable rule that a few examples
    # restore -- independent facts do not generalize across a subset, so the
    # meaningful budget is the number of restudy *gradient steps* on the full
    # set A, not the number of distinct facts. From the identical post-B
    # checkpoint we restudy all of set A for k steps and read recall; the
    # acquired branch, if it retains a latent trace, reaches threshold in fewer
    # steps than the novice learning set A from scratch. Each k reloads post-B so
    # the budgets are independent (cost = steps-to-tau in analysis).
    curve = []
    for k in budgets:
        ckpt.load_into(trainable, post_b_dir)
        _train(trainable, tokenizer, target_task, cfg, k, cfg.seed + k)
        score = _eval_open(ft, target_task, cfg)
        curve.append({"k": k, "steps": k, "target_code": score})
        logger.info("[%s] restudy steps=%d setA=%.3f", branch, k, score["greedy"])
    result["restudy"] = curve
    result["code_drop"] = (result["post_A"]["target_code"]["greedy"]
                           - result["post_B"]["target_code"]["greedy"])
    result["wall_time_sec"] = time.time() - t0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("FACTS MEMORY %s done -> %s", branch, out_path)
    return result
