"""Prospective, counterbalanced restorer-history x prompt-format experiment.

Five independent seeds are the replication units; two acquisition assignments
per seed counterbalance item identity. No cell trains on either evaluated set.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .persistence_diagnostic import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (120, 121, 122, 123, 124)
FORMATS = ("canonical", "suffix_instruction")
BUDGETS = (8, 32)
ASSIGNMENTS = {"AC": ("A", "B", "C", "D"), "BD": ("B", "A", "D", "C")}


def blocked_split(items, lengths, seed, size=150):
    """Randomize length-matched quartets; preserve matched ordering across sets."""
    if len(items) != len(lengths) or len({x["id"] for x in items}) != len(items):
        raise ValueError("duplicate IDs or inconsistent token lengths")
    rng = random.Random(seed + 20401)
    buckets = defaultdict(list)
    for item, length in zip(items, lengths):
        buckets[length].append(item)
    blocks = []
    for length in sorted(buckets):
        bucket = list(buckets[length])
        rng.shuffle(bucket)
        for start in range(0, len(bucket) - 3, 4):
            block = bucket[start:start + 4]
            rng.shuffle(block)
            blocks.append(block)
    rng.shuffle(blocks)
    if len(blocks) < size:
        raise ValueError(f"Only {len(blocks)} complete answer-length blocks; need {size}")
    return {key: [block[i] for block in blocks[:size]] for i, key in enumerate("ABCD")}


def contrast(values):
    """History/format effects and interaction on target acquired-minus-withheld gap."""
    ac, ax = (values[f"acquired/{f}"] for f in FORMATS)
    wc, wx = (values[f"withheld/{f}"] for f in FORMATS)
    return {"history": ((ac - wc) + (ax - wx)) / 2,
            "format": ((ax - ac) + (wx - wc)) / 2,
            "interaction": (ax - wx) - (ac - wc)}


def prepare(root):
    from .config import ExperimentConfig
    root = Path(root).resolve()
    if root.exists():
        raise FileExistsError("Use a new campaign folder; never overwrite a frozen plan")
    runs = []
    for seed in SEEDS:
        cfg = ExperimentConfig.from_yaml(ROOT / "configs/realknow_llama3b_interaction.yaml")
        cfg.seed = seed
        cfg.name = "restorer_history_format_v1"
        cfg.output_dir = str(root / f"seed{seed}")
        runs.append({"config": cfg.to_dict(), "output": str(Path(cfg.output_dir) / "result.json")})
    tracked = ["restorer_factorial.py", "realknow_memory.py", "review_followup.py",
               "facts_memory.py", "persistence_diagnostic.py", "pipeline.py", "config.py",
               "checkpoint.py", "data/realknow.py", "data/tasks.py", "data/classification.py",
               "data/review_tasks.py", "codebook_memory.py", "training/sft.py",
               "training/base.py", "training/_batching.py"]
    manifest = {"version": 1, "seeds": SEEDS, "runs": runs, "formats": FORMATS,
                "assignments": ASSIGNMENTS, "budgets": BUDGETS, "primary_budget": 8,
                "acquisition_microbatches": 600, "interference_microbatches": 400,
                "primary_scoring": "strict_first_line", "set_size": 150, "pool_size": 2000,
                "seed_unit": "average both counterbalanced assignments before summarizing five seeds",
                "primary_contrast": "acquired-restorer minus withheld-restorer target recovery gap, averaged over formats",
                "secondary": ["format main effect", "history-by-format interaction", "k=32",
                              "likelihood", "legacy scoring", "held-out DBpedia utility"],
                "reporting": "all seeds and cells; no exclusions based on outcomes; SD is sample SD",
                "interpretation_gates": {"acquired_target_and_restorer_recall_min": 0.8,
                                         "post_interference_recall_max": 0.1,
                                         "post_interference_heldout_dbpedia_min": 0.8},
                "gate_policy": "annotate each run, do not filter, and report failed gates",
                "hardware": "A100 requested for every run; record exact GPU and software versions",
                "code_sha256": {str(ROOT / "recoverable_forgetting" / p):
                                digest(ROOT / "recoverable_forgetting" / p) for p in tracked}}
    atomic_json(root / "manifest.json", manifest)
    return manifest


def run(manifest_path, index):
    import torch
    import transformers
    import peft
    from . import checkpoint as ckpt
    from .config import ExperimentConfig
    from .data.realknow import load_realknow_pool, build_qa_task, build_prompted_qa_task, SYNTAX_PROMPT_FNS
    from .data.tasks import load_task
    from .data.review_tasks import heldout_interference
    from .facts_memory import _train
    from .pipeline import build_models, _seed_everything, _eval_new_task
    from .realknow_memory import _base_greedy_flags
    from .review_followup import evaluate

    m = json.loads(Path(manifest_path).read_text())
    for path, fingerprint in m["code_sha256"].items():
        if digest(path) != fingerprint:
            raise ValueError(f"Frozen code changed: {path}")
    entry = m["runs"][index]
    cfg = ExperimentConfig.from_dict(entry["config"])
    out = Path(entry["output"])
    result = json.loads(out.read_text()) if out.exists() else {
        "status": "running", "seed": cfg.seed, "manifest_sha256": digest(manifest_path),
        "assignments": {}, "runtime": {"torch": torch.__version__,
        "transformers": transformers.__version__, "peft": peft.__version__,
        "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda}}
    if result["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Result belongs to a different manifest")
    if result["status"] == "complete":
        return
    if result["runtime"]["gpu"] != torch.cuda.get_device_name():
        raise ValueError("Resume must use the same GPU model")
    _seed_everything(cfg.seed)
    base, ft, model, tok = build_models(cfg, separate_full_base=False)
    initial = str(out.parent / "checkpoints/initial")
    if not ckpt.has_checkpoint(initial):
        ckpt.save(model, initial)
    split_path = out.parent / "split.json"
    if not split_path.exists():
        pool = load_realknow_pool(cfg.seed, m["pool_size"])
        flags = _base_greedy_flags(base, pool, cfg)
        eligible = []
        for item, correct in zip(pool, flags):
            # Exclude length overflow before randomization, not after results.
            lengths = [len(tok(fn(item["question"]), add_special_tokens=True).input_ids)
                       + len(tok(" " + item["answers"][0], add_special_tokens=False).input_ids) + 1
                       for fn in (SYNTAX_PROMPT_FNS[f] for f in FORMATS)]
            if not correct and max(lengths) <= cfg.seq_len:
                eligible.append(item)
        lengths = [len(tok(" " + x["answers"][0], add_special_tokens=False).input_ids) for x in eligible]
        groups = blocked_split(eligible, lengths, cfg.seed, m["set_size"])
        atomic_json(split_path, {"groups": groups, "pool": pool, "base_correct": flags,
                                "manifest_sha256": digest(manifest_path)})
    split = json.loads(split_path.read_text())
    if split["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Split belongs to another plan")
    if "split_sha256" in result and result["split_sha256"] != digest(split_path):
        raise ValueError("Frozen item split changed")
    result["split_sha256"] = digest(split_path)
    groups = split["groups"]
    tasks = {key: build_qa_task(key, items) for key, items in groups.items()}
    db = load_task("dbpedia", n=cfg.n_train_examples, seed=cfg.seed)
    heldout = heldout_interference(cfg, db)  # rejects synthetic fallback and overlapping prompts

    def measure(keys):
        return {key: evaluate(ft, tasks[key], cfg, [x["answers"] for x in groups[key]]) for key in keys}

    def load(path):
        if not ckpt.load_into(model, str(path)):
            raise RuntimeError(f"Missing checkpoint: {path}")

    for assignment, (target, novice, restorer, withheld) in ASSIGNMENTS.items():
        print(f"seed={cfg.seed} assignment={assignment}", flush=True)
        state = result["assignments"].setdefault(assignment, {"cells": {}})
        ap = out.parent / f"checkpoints/{assignment}/acquisition"
        bp = out.parent / f"checkpoints/{assignment}/postB"
        if "post_interference" not in state:
            if "acquisition" not in state:
                load(initial)
                _seed_everything(cfg.seed)
                acquisition = build_qa_task("acquisition", groups[target] + groups[restorer])
                state["acquisition_training"] = _train(model, tok, acquisition, cfg, 600, cfg.seed)
                ckpt.save(model, str(ap))
                state["acquisition"] = measure("ABCD")
                atomic_json(out, result)
            load(ap)
            _seed_everything(cfg.seed + 10000)
            state["interference_training"] = _train(model, tok, db, cfg, 400, cfg.seed + 10000)
            ckpt.save(model, str(bp))
            state["post_interference"] = measure("ABCD")
            state["post_dbpedia_heldout"] = _eval_new_task(ft, heldout, cfg)
            state["roles"] = {"target": target, "novice": novice,
                              "restorer_acquired": restorer, "restorer_withheld": withheld}
            state["gates"] = {
                "acquisition": all(state["acquisition"][key]["means"]["strict_first_line"] >= .8
                                   for key in (target, restorer)),
                "interference": all(state["post_interference"][key]["means"]["strict_first_line"] <= .1
                                    for key in (target, restorer)),
                "new_task": state["post_dbpedia_heldout"] >= .8}
            atomic_json(out, result)
        for history, group in (("acquired", restorer), ("withheld", withheld)):
            for fmt in FORMATS:
                task = build_prompted_qa_task(f"{history}_{fmt}", groups[group], SYNTAX_PROMPT_FNS[fmt])
                for budget in BUDGETS:
                    key = f"{history}/{fmt}/{budget}"
                    if key in state["cells"]:
                        continue
                    print(f"seed={cfg.seed} assignment={assignment} cell={key}", flush=True)
                    load(bp)
                    _seed_everything(cfg.seed + 30000 + budget)
                    training = _train(model, tok, task, cfg, budget, cfg.seed + 30000 + budget)
                    state["cells"][key] = {"evaluation": measure((target, novice)), "training": training,
                                           "dbpedia_heldout": _eval_new_task(ft, heldout, cfg)}
                    atomic_json(out, result)
    result["status"] = "complete"
    atomic_json(out, result)


def summarize(manifest_path):
    m = json.loads(Path(manifest_path).read_text())
    per_seed, missing = [], []
    for entry in m["runs"]:
        path = Path(entry["output"])
        d = json.loads(path.read_text()) if path.exists() else {}
        if d.get("status") != "complete":
            missing.append(entry["config"]["seed"])
            continue
        if d["manifest_sha256"] != digest(manifest_path):
            raise ValueError("Manifest mismatch")
        for budget in BUDGETS:
            assignments = []
            for name, (target, novice, _, _) in ASSIGNMENTS.items():
                state = d["assignments"][name]
                values = {}
                for history in ("acquired", "withheld"):
                    for fmt in FORMATS:
                        cell = state["cells"][f"{history}/{fmt}/{budget}"]["evaluation"]
                        values[f"{history}/{fmt}"] = (cell[target]["means"]["strict_first_line"]
                                                       - cell[novice]["means"]["strict_first_line"])
                assignments.append({**values, **contrast(values)})
            per_seed.append({"seed": d["seed"], "budget": budget,
                             **{key: statistics.mean(x[key] for x in assignments) for key in assignments[0]}})
    summary = {"status": "incomplete" if missing else "complete", "missing_seeds": missing,
               "manifest_sha256": digest(manifest_path), "per_seed": per_seed}
    # Never label partial aggregates as the planned five-seed result.
    if not missing:
        summary["aggregate"] = {str(k): {key: {
            "mean": statistics.mean(row[key] for row in per_seed if row["budget"] == k),
            "sd": statistics.stdev(row[key] for row in per_seed if row["budget"] == k)}
            for key in per_seed[0] if key not in ("seed", "budget")} for k in BUDGETS}
    atomic_json(Path(manifest_path).parent / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    elif args.summarize:
        print(json.dumps(summarize(args.manifest), indent=2))
    else:
        run(args.manifest, args.index)
