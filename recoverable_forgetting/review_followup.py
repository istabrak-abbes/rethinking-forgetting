"""Frozen September 2026 scoring/utility audit; never overwrites original runs.

Replay uses the historical seed+k order. Separate C-only sensitivity cells use
one fixed shuffle seed across budgets, with a fresh optimizer at each restart.
New semantic views are evaluation-only and must never select training recipes.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
from pathlib import Path

from .config import ExperimentConfig
from .data.realknow import _answer_segment, _normalize
from .data import review_tasks  # register the no-fallback held-out GSM8K loader

FROZEN_VIEWS = {
    "record": {
        "profession": "Person: {name}\nRequested record field: occupation\nValue:",
        "home_city": "Person: {name}\nRequested record field: city of residence\nValue:",
        "instrument": "Person: {name}\nRequested record field: instrument played\nValue:",
        "pet": "Person: {name}\nRequested record field: pet species\nValue:",
    },
    "interview": {
        "profession": "Tell me the job held by {name}. Give only the job name.\nReply:",
        "home_city": "Tell me the city where {name} resides. Give only the city name.\nReply:",
        "instrument": "Name the musical instrument that {name} plays. Give only its name.\nReply:",
        "pet": "Name the type of pet owned by {name}. Give only the animal name.\nReply:",
    },
}


def strict_match(completion, golds, *, first_line=True):
    """Normalized equality, not mention matching; negatives stay negatives."""
    answer = _normalize(_answer_segment(completion) if first_line else completion)
    return bool(answer) and any(answer == _normalize(gold) for gold in golds)


def frozen_task(entities, view):
    from .data.synthfacts import ATTRIBUTES, ATTRIBUTE_VALUES, value_verifier
    from .data.tasks import NewTask
    examples, lookup = [], {}
    for name, attrs in entities:
        for attr in ATTRIBUTES:
            prompt = FROZEN_VIEWS[view][attr].format(name=name)
            examples.append((prompt, attrs[attr]))
            lookup[prompt] = (attrs[attr], attr)
    def reward(prompt, completion):
        gold, attr = lookup[prompt]
        return float(value_verifier(gold, ATTRIBUTE_VALUES[attr])(completion))
    return NewTask("frozen_" + view, [], [], reward, examples)


def evaluate(model, task, cfg, golds=None):
    from .codebook_memory import _mean_logliks
    pairs = [(p, " " + g) for p, g in task.eval_examples]
    # Reject truncation rather than silently scoring only part of an answer.
    for prompt, answer in pairs:
        length = len(model.tokenizer(prompt, add_special_tokens=True).input_ids)
        length += len(model.tokenizer(answer, add_special_tokens=False).input_ids)
        if length > cfg.seq_len:
            raise ValueError("likelihood pair exceeds seq_len; no partial scoring allowed")
    likelihoods = _mean_logliks(model, pairs, cfg.seq_len, batch_size=2)
    rows = []
    for i, ((prompt, gold), ll) in enumerate(zip(task.eval_examples, likelihoods)):
        raw = model.generate(prompt, temperature=0.0, n=1,
                             max_new_tokens=cfg.open_max_new_tokens)[0]
        variants = golds[i] if golds is not None else [gold]
        rows.append({"item_index": i, "prompt": prompt,
                     "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                     "gold_variants": variants, "raw_completion": raw,
                     "legacy": float(task.reward(prompt, raw)),
                     "strict_first_line": float(strict_match(raw, variants)),
                     "strict_full_completion": float(strict_match(raw, variants, first_line=False)),
                     "primary_gold_mean_token_logprob": ll})
    keys = ("legacy", "strict_first_line", "strict_full_completion",
            "primary_gold_mean_token_logprob")
    return {"n": len(rows), "means": {k: sum(r[k] for r in rows) / len(rows)
                                       for k in keys}, "items": rows}


def run(source: Path, output: Path, budgets):
    from . import checkpoint as ckpt
    from .data.realknow import build_qa_task
    from .data.synthfacts import build_entity_splits, build_semantic_fact_task
    from .data.tasks import load_task
    from .facts_memory import _train
    from .pipeline import _eval_new_task, _seed_everything, build_models
    from .realknow_memory import build_realknow_split, split_path

    original = json.loads(source.read_text())
    cfg = ExperimentConfig.from_dict(original["config"])
    kw = cfg.method_kwargs or {}
    semantic = "semantic_holdout" in original["design"]
    suffix = "semantic_holdout_postB" if semantic else "realknow_interaction_postB"
    checkpoint = ckpt.ckpt_dir(cfg, suffix)
    if not ckpt.has_checkpoint(checkpoint):
        raise FileNotFoundError(checkpoint)
    if not semantic and not split_path(cfg).exists():
        raise FileNotFoundError("Historical item split is required for an exact replay")
    _seed_everything(cfg.seed)
    base, ft, trainable, tokenizer = build_models(cfg, separate_full_base=False)
    views, golds = {}, {}
    if semantic:
        splits = build_entity_splits(cfg.seed, n_per_split=int(kw.get("sh_entities_per_set", 30)))
        entities = dict(zip("ABC", (splits[k] for k in ("acquired", "novice", "interference"))))
        restudy = {k: build_semantic_fact_task(k, v, "restoration") for k, v in entities.items()}
        views["development"] = {k: build_semantic_fact_task(k, v, "acquisition")
                                for k, v in entities.items()}
        for view in FROZEN_VIEWS:
            views[view] = {k: frozen_task(v, view) for k, v in entities.items()}
        training = {p for v in entities.values() for p, _ in
                    build_semantic_fact_task("audit", v,
                        ("acquisition", "acquisition_alt", "restoration")).sft_examples}
        old_eval = {p for t in views["development"].values() for p, _ in t.eval_examples}
        for view in FROZEN_VIEWS:
            evaluated = {p for t in views[view].values() for p, _ in t.eval_examples}
            if evaluated & (training | old_eval):
                raise ValueError("frozen view overlaps an old training/evaluation prompt")
    else:
        split = build_realknow_split(base, cfg, tokenizer)
        items = dict(zip("ABC", (split[k] for k in ("acquired", "novice", "disjoint_known"))))
        if any(len(v) != original["split"][k] for k, v in items.items()):
            raise ValueError("Reloaded item counts differ from the original experiment")
        restudy = {k: build_qa_task(k, v) for k, v in items.items()}
        views["canonical"] = restudy
        golds = {k: [it["answers"] for it in v] for k, v in items.items()}
    training_interference = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    interference = review_tasks.heldout_interference(cfg, training_interference)
    spec = {"source": str(source.resolve()),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "utility_loader_sha256": hashlib.sha256(Path(review_tasks.__file__).read_bytes()).hexdigest(),
            "config": cfg.to_dict(), "checkpoint": str(checkpoint), "budgets": budgets,
            "frozen_views": FROZEN_VIEWS if semantic else {},
            "likelihood": "primary gold, question-conditioned, mean token logprob, full vocabulary, no EOS",
            "new_task_eval": "128 disjoint DBpedia examples or first 128 official GSM8K test examples; historical verifier",
            "new_task_examples": [list(row) for row in interference.eval_examples[:128]],
            "new_task_training_overlap": len(
                {p for p, _ in interference.eval_examples} &
                {p for p, _ in training_interference.sft_examples})}
    if spec["new_task_training_overlap"]:
        raise ValueError("interference utility evaluation overlaps training")
    result = {"spec": spec, "status": "running", "cells": []}
    if output.exists():
        result = json.loads(output.read_text())
        if result["spec"] != spec:
            raise ValueError("refusing to resume a different audit specification")
    def save():
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
        temporary.replace(output)
    lr = float(kw.get("sh_restudy_lr" if semantic else "cm_restudy_lr") or cfg.lr)
    cells = [("baseline", 0, "none", 1.0)]
    cells += [("historical", k, arm, 1.0) for k in budgets for arm in "ABC"]
    cells += [("fixed_prefix", k, "C", 1.0) for k in (8, 16, 32)]
    cells += [("fixed_prefix", 8, "C", scale) for scale in (0.5, 2.0)]
    for mode, k, arm, scale in cells:
        key = [mode, k, arm, scale]
        if any(row["key"] == key for row in result["cells"]):
            continue
        if not ckpt.load_into(trainable, checkpoint):
            raise RuntimeError(f"failed to reload {checkpoint}")
        train_seed = cfg.seed + k if mode == "historical" else cfg.seed
        _seed_everything(train_seed)
        if k:
            _train(trainable, tokenizer, restudy[arm],
                   dataclasses.replace(cfg, lr=lr * scale), k, train_seed)
        targets = "AB" if arm in ("none", "C") else arm
        row = {"key": key, "lr": lr * scale, "shuffle_seed": train_seed,
               "evaluation": {view: {target: evaluate(ft, tasks[target], cfg, golds.get(target))
                                      for target in targets} for view, tasks in views.items()},
               "interference_task_accuracy": _eval_new_task(ft, interference, cfg)}
        # Report replay drift rather than quietly treating regenerated outputs
        # as identical to the old aggregate-only restoration artifacts.
        reference_view = "development" if semantic else "canonical"
        if mode == "baseline":
            expected = {target: original["post_B"][target if semantic else
                        {"A": "acquired_A", "B": "novice_B"}[target]]["greedy"]
                        for target in targets}
        elif mode == "historical":
            old = next(r for r in original["restudy"] if r["k"] == k)
            names = ({"A": "acquired_direct", "B": "withheld_direct"} if semantic else
                     {"A": "acquired_direct", "B": "novice_direct"})
            if arm == "C":
                names = ({"A": "acquired_after_C", "B": "withheld_after_C"} if semantic else
                         {"A": "acquired_disjoint", "B": "novice_disjoint"})
            expected = {target: old[names[target]] for target in targets}
        else:
            expected = {}
        row["legacy_replay_drift"] = {
            target: row["evaluation"][reference_view][target]["means"]["legacy"] - value
            for target, value in expected.items()}
        result["cells"].append(row)
        save()
        logging.info("completed %s: %s", output.name, key)
    result["status"] = "complete"
    save()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    run(args.source, args.output, args.budgets)


if __name__ == "__main__":
    main()
