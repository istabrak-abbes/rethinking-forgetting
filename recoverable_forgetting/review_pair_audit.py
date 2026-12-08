"""Replay the two headline comparisons with raw outputs and strict scoring.

Frozen scope: all nine headline and seven randomized-acquisition seeds, original
items/recipes, acquisition and post-interference states, and independent restudy
budgets 2/4/8/16/32. Never overwrites historical results or checkpoints. Both
branches must have byte-identical saved post-B adapters. Acquisition is replayed
only when originally trained; it is explicitly marked as reconstructed.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
from pathlib import Path

from . import checkpoint as ckpt
from .config import ExperimentConfig
from . import review_followup as scoring

BUDGETS = (2, 4, 8, 16, 32)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def preflight(acquired_source, novice_source):
    sources = [Path(acquired_source), Path(novice_source)]
    original = [json.loads(path.read_text()) for path in sources]
    if [row.get("branch") for row in original] != ["acquired", "novice"]:
        raise ValueError("expected one acquired and one novice source in that order")
    if original[0]["config"] != original[1]["config"]:
        raise ValueError("paired configs differ")
    cfg = ExperimentConfig.from_dict(original[0]["config"])
    if cfg.finetune_mode != "lora":
        raise ValueError("headline replay is scoped to the existing LoRA experiments")
    from .realknow_memory import split_path
    if not split_path(cfg).is_file():
        raise FileNotFoundError("exact historical item split is required")
    paths = [Path(ckpt.ckpt_dir(cfg, f"realknow_{branch}_postB"))
             for branch in ("acquired", "novice")]
    hashes = [digest(path / "adapter_model.safetensors") for path in paths]
    if hashes[0] != hashes[1]:
        raise ValueError("paired post-interference adapters are not identical")
    for row in original:
        grid = [item["k"] for item in row["restudy"]]
        if len(grid) != len(set(grid)) or not set(BUDGETS).issubset(grid):
            raise ValueError("missing or duplicate historical restudy budget")
    return cfg, original, paths[0], hashes[0]


def run(acquired_source, novice_source, output):
    from .data.realknow import build_qa_task
    from .data.tasks import load_task
    from .data import review_tasks
    from .facts_memory import _train
    from .pipeline import _eval_new_task, _seed_everything, build_models
    from .realknow_memory import build_realknow_split, split_path
    import torch

    acquired_source, novice_source, output = map(Path, (acquired_source, novice_source, output))
    cfg, original, checkpoint, checkpoint_hash = preflight(acquired_source, novice_source)
    kw = cfg.method_kwargs or {}
    _seed_everything(cfg.seed)
    base, ft, trainable, tokenizer = build_models(cfg, separate_full_base=False)
    split = build_realknow_split(base, cfg, tokenizer)
    items = {"A": split["acquired"], "B": split["novice"]}
    for key, branch in (("A", "acquired"), ("B", "novice")):
        if len(items[key]) != original[0]["split"][branch]:
            raise ValueError("historical item count changed")
    tasks = {key: build_qa_task(key, rows) for key, rows in items.items()}
    golds = {key: [row["answers"] for row in rows] for key, rows in items.items()}
    train_interference = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    utility = review_tasks.heldout_interference(cfg, train_interference)
    spec = {
        "source": str(acquired_source.resolve()),
        "novice_source": str(novice_source.resolve()),
        "source_sha256": digest(acquired_source), "novice_source_sha256": digest(novice_source),
        "runner_sha256": digest(__file__), "scoring_sha256": digest(scoring.__file__),
        "utility_loader_sha256": digest(review_tasks.__file__),
        "split_sha256": digest(split_path(cfg)), "config": cfg.to_dict(),
        "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
        "paired_checkpoints_identical": True, "budgets": list(BUDGETS),
        "acquisition_reconstructed": kw.get("rk_design") == "randomized",
        "new_task_examples": [list(row) for row in utility.eval_examples],
        "new_task_training_overlap": len({p for p, _ in utility.eval_examples} &
                                        {p for p, _ in train_interference.sft_examples}),
    }
    if spec["new_task_training_overlap"]:
        raise ValueError("held-out new-task evaluation overlaps training")
    result = {"spec": spec, "status": "running", "cells": [], "runtime": {
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}}
    if output.exists():
        result = json.loads(output.read_text())
        if result["spec"] != spec:
            raise ValueError("refusing to resume changed audit specification")
        if result["status"] == "complete":
            return result
    lr = float(kw.get("cm_restudy_lr") or cfg.lr)
    cells = [("acquisition", 0, "none", 1.0), ("baseline", 0, "none", 1.0)]
    cells += [("historical", k, arm, 1.0) for k in BUDGETS for arm in "AB"]
    for mode, budget, arm, scale in cells:
        key = [mode, budget, arm, scale]
        if any(row["key"] == key for row in result["cells"]):
            continue
        seed = cfg.seed + budget if mode == "historical" else cfg.seed
        _seed_everything(seed)
        if mode == "acquisition":
            if spec["acquisition_reconstructed"]:
                _train(trainable, tokenizer, tasks["A"], cfg,
                       int(kw.get("rk_phase_a_steps", cfg.n_train_steps)), cfg.seed)
        else:
            if not ckpt.load_into(trainable, str(checkpoint)):
                raise RuntimeError("cannot reload historical post-B adapter")
            if budget:
                _train(trainable, tokenizer, tasks[arm], dataclasses.replace(cfg, lr=lr), budget, seed)
        targets = "AB" if arm == "none" else arm
        evaluations = {target: scoring.evaluate(ft, tasks[target], cfg, golds[target])
                       for target in targets}
        expected = {}
        for target in targets:
            old = original[0 if target == "A" else 1]
            if mode in ("acquisition", "baseline"):
                phase = "post_A" if mode == "acquisition" else "post_B"
                expected[target] = old[phase]["target_code"]["greedy"]
            else:
                expected[target] = next(r for r in old["restudy"] if r["k"] == budget)["target_code"]["greedy"]
        result["cells"].append({
            "key": key, "lr": cfg.lr if mode == "acquisition" else lr,
            "shuffle_seed": seed, "evaluation": {"canonical": evaluations},
            "interference_task_accuracy": _eval_new_task(ft, utility, cfg),
            "legacy_replay_drift": {target: evaluations[target]["means"]["legacy"] - expected[target]
                                    for target in targets},
        })
        result["status"] = "complete" if len(result["cells"]) == len(cells) else "running"
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
        temporary.replace(output)
        logging.info("completed %s: %s", output, key)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    entry = json.loads(args.manifest.read_text())[args.index]
    run(entry["source"], entry["novice_source"], entry["output"])
