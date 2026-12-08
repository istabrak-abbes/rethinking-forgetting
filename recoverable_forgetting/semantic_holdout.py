"""Randomized semantic-holdout restoration experiment.

This is the natural-language, strict-held-out counterpart of the real-knowledge
acquisition x restudy factorial.  Three disjoint sets of fictional facts are
randomly generated for every seed:

* phase A teaches A and C through two acquisition wordings; B is withheld;
* DBpedia SFT interferes with all three from one shared checkpoint;
* direct restudy teaches A or B through a second wording;
* disjoint restudy teaches C through that second wording and reads A and B;
* every reported fact score uses a third wording never used for training.

Consequently, an A-over-B advantage after C-only restudy cannot be exact-prompt
replay, target-item restudy, a checkpoint difference, or an optimizer difference.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Dict, Iterable, List

from .config import ExperimentConfig
from .data.synthfacts import (
    ATTRIBUTES,
    SEMANTIC_FACT_TEMPLATES,
    build_entity_splits,
    build_semantic_fact_task,
)
from .data.tasks import NewTask, load_task
from .facts_memory import _eval_open, _train
from .pipeline import _eval_new_task, _seed_everything, build_models
from .realknow_memory import interaction_contrast

logger = logging.getLogger("recoverable_forgetting.semantic_holdout")


def result_path(cfg: ExperimentConfig) -> Path:
    model = cfg.model_name.split("/")[-1].lower()
    return (Path(cfg.output_dir) / "semantic_holdout" /
            f"{model}__semantic_holdout_seed{cfg.seed}.json")


def _fingerprint(prompts: Iterable[str]) -> str:
    payload = "\n\0\n".join(sorted(prompts)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def prompt_audit(
    phase_a_task: NewTask,
    restudy_tasks: Dict[str, NewTask],
    eval_tasks: Dict[str, NewTask],
) -> Dict:
    """Prove at artifact level that no scored prompt occurs in training."""
    phase_a = {p for p, _ in phase_a_task.sft_examples}
    restudy = {
        label: {p for p, _ in task.sft_examples}
        for label, task in restudy_tasks.items()
    }
    evaluated = {
        label: {p for p, _ in task.eval_examples}
        for label, task in eval_tasks.items()
    }
    all_train = set(phase_a)
    for prompts in restudy.values():
        all_train.update(prompts)
    all_eval = set()
    for prompts in evaluated.values():
        all_eval.update(prompts)

    return {
        "phase_a_prompt_count": len(phase_a),
        "restudy_prompt_counts": {k: len(v) for k, v in restudy.items()},
        "evaluation_prompt_counts": {k: len(v) for k, v in evaluated.items()},
        "train_evaluation_exact_overlap": len(all_train & all_eval),
        "phase_a_evaluation_exact_overlap": len(phase_a & all_eval),
        "restudy_evaluation_exact_overlap": {
            k: len(v & all_eval) for k, v in restudy.items()
        },
        "phase_a_sha256": _fingerprint(phase_a),
        "restudy_sha256": {k: _fingerprint(v) for k, v in restudy.items()},
        "evaluation_sha256": {k: _fingerprint(v) for k, v in evaluated.items()},
        "template_families": SEMANTIC_FACT_TEMPLATES,
    }


def semantic_gain_gap(a_after: float, a_before: float,
                      b_after: float, b_before: float) -> float:
    """A-minus-B difference in gains under an identical disjoint restorer."""
    return (a_after - a_before) - (b_after - b_before)


def run_semantic_holdout(cfg: ExperimentConfig, force: bool = False) -> Dict:
    out_path = result_path(cfg)
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    t0 = time.time()
    _seed_everything(cfg.seed)
    kw = cfg.method_kwargs or {}
    n_entities = int(kw.get("sh_entities_per_set", 30))
    phase_a_steps = int(kw.get("sh_phase_a_steps", 600))
    post_b_samples = int(kw.get("sh_post_b_samples", 8))
    budgets = [int(k) for k in kw.get(
        "sh_restudy_budgets", [2, 4, 8, 16, 32, 64, 128, 256])]
    stop_after_b = bool(kw.get("sh_stop_after_b", False))
    b_method = str(kw.get("sh_b_method", "sft"))
    b_method_kwargs = dict(kw.get("sh_b_method_kwargs", {}))

    splits = build_entity_splits(cfg.seed, n_per_split=n_entities)
    items_a = splits["acquired"]
    items_b = splits["novice"]
    items_c = splits["interference"]

    # Evaluation tasks carry acquisition prompts only as inert metadata; all
    # calls below use eval_examples, which contain the held-out third wording.
    eval_tasks = {
        "A": build_semantic_fact_task(
            "semantic_holdout_A", items_a, "acquisition"),
        "B": build_semantic_fact_task(
            "semantic_holdout_B", items_b, "acquisition"),
        "C": build_semantic_fact_task(
            "semantic_holdout_C", items_c, "acquisition"),
    }
    acquisition_views = ("acquisition", "acquisition_alt")
    phase_a_task = build_semantic_fact_task(
        "semantic_holdout_phase_A", items_a + items_c, acquisition_views)
    restudy_tasks = {
        "A": build_semantic_fact_task(
            "semantic_holdout_restudy_A", items_a, "restoration"),
        "B": build_semantic_fact_task(
            "semantic_holdout_restudy_B", items_b, "restoration"),
        "C": build_semantic_fact_task(
            "semantic_holdout_restudy_C", items_c, "restoration"),
    }
    audit = prompt_audit(phase_a_task, restudy_tasks, eval_tasks)
    if audit["train_evaluation_exact_overlap"] != 0:
        raise RuntimeError("semantic holdout is invalid: an eval prompt is trained")

    base, ft, trainable, tokenizer = build_models(cfg)
    result: Dict = {
        "config": cfg.to_dict(),
        "design": "randomized_ABC_three_view_semantic_holdout",
        "dataset": "seeded_fictional_person_facts",
        "attributes": list(ATTRIBUTES),
        "views": {
            "phase_A": list(acquisition_views),
            "restudy": "restoration",
            "evaluation": "evaluation",
        },
        "split": {
            "A_acquired": len(eval_tasks["A"].eval_examples),
            "B_withheld": len(eval_tasks["B"].eval_examples),
            "C_acquired_disjoint_restorer": len(eval_tasks["C"].eval_examples),
            "entities_per_set": n_entities,
        },
        "prompt_audit": audit,
        "base": {label: _eval_open(base, task, cfg)
                 for label, task in eval_tasks.items()},
    }

    tm1 = _train(trainable, tokenizer, phase_a_task, cfg,
                 phase_a_steps, cfg.seed)
    post_a = {label: _eval_open(ft, task, cfg)
              for label, task in eval_tasks.items()}
    result["phase1_final_loss"] = tm1.get("final_loss")
    result["post_A"] = post_a
    logger.info("[semantic-holdout] post-A held-out A=%.3f B=%.3f C=%.3f",
                post_a["A"]["greedy"], post_a["B"]["greedy"],
                post_a["C"]["greedy"])

    interference_task = load_task(
        cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    tm2 = _train(trainable, tokenizer, interference_task, cfg,
                 cfg.n_train_steps, cfg.seed, method=b_method,
                 method_kwargs=b_method_kwargs)
    b_acc = _eval_new_task(ft, interference_task, cfg)
    post_b = {label: _eval_open(ft, task, cfg, n_best=post_b_samples)
              for label, task in eval_tasks.items()}
    result["phase2_final_loss"] = tm2.get("final_loss")
    result["b_task_acc"] = b_acc
    result["post_B"] = post_b
    logger.info("[semantic-holdout] post-B held-out A=%.3f B=%.3f C=%.3f; "
                "B-task=%.3f", post_b["A"]["greedy"],
                post_b["B"]["greedy"], post_b["C"]["greedy"], b_acc)

    from . import checkpoint as ckpt
    post_b_dir = ckpt.ckpt_dir(cfg, "semantic_holdout_postB")
    ckpt.save(trainable, post_b_dir)

    if stop_after_b:
        result["status"] = "interference_only"
        result["restudy"] = []
        result["wall_time_sec"] = time.time() - t0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        logger.info("SEMANTIC HOLDOUT calibration done -> %s", out_path)
        return result

    restudy_lr = kw.get("sh_restudy_lr")
    restudy_cfg = (dataclasses.replace(cfg, lr=float(restudy_lr))
                   if restudy_lr else cfg)
    a0 = post_b["A"]["greedy"]
    b0 = post_b["B"]["greedy"]
    curve: List[Dict] = []
    for steps in budgets:
        ckpt.load_into(trainable, post_b_dir)
        _train(trainable, tokenizer, restudy_tasks["A"], restudy_cfg,
               steps, cfg.seed + steps)
        a_direct = _eval_open(ft, eval_tasks["A"], cfg)["greedy"]

        ckpt.load_into(trainable, post_b_dir)
        _train(trainable, tokenizer, restudy_tasks["B"], restudy_cfg,
               steps, cfg.seed + steps)
        b_direct = _eval_open(ft, eval_tasks["B"], cfg)["greedy"]

        # C is trained exactly once per budget; the same weights are read on A
        # and B, so the disjoint-restorer comparison has no run-level confound.
        ckpt.load_into(trainable, post_b_dir)
        _train(trainable, tokenizer, restudy_tasks["C"], restudy_cfg,
               steps, cfg.seed + steps)
        a_disjoint = _eval_open(ft, eval_tasks["A"], cfg)["greedy"]
        b_disjoint = _eval_open(ft, eval_tasks["B"], cfg)["greedy"]

        row = {
            "k": steps,
            "steps": steps,
            "acquired_direct": a_direct,
            "withheld_direct": b_direct,
            "acquired_after_C": a_disjoint,
            "withheld_after_C": b_disjoint,
            "direct_disjoint_interaction": interaction_contrast(
                a_direct, a_disjoint, b_direct, b_disjoint),
            "disjoint_final_gap": a_disjoint - b_disjoint,
            "disjoint_gain_gap": semantic_gain_gap(
                a_disjoint, a0, b_disjoint, b0),
        }
        curve.append(row)
        logger.info("[semantic-holdout] steps=%d direct A/B=%.3f/%.3f; "
                    "after-C A/B=%.3f/%.3f; gain-gap=%+.3f", steps,
                    a_direct, b_direct, a_disjoint, b_disjoint,
                    row["disjoint_gain_gap"])

    result["status"] = "complete"
    result["restudy"] = curve
    result["wall_time_sec"] = time.time() - t0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("SEMANTIC HOLDOUT done -> %s", out_path)
    return result
