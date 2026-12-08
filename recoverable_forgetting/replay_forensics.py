"""Bounded technical replication of the discrepant seed-47 Llama cells.

Three identical fresh-process repeats are technical repetitions, not new seeds.
Historical artifacts and shared training/evaluation implementations are read-only.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path

from .config import ExperimentConfig

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/recoverable_forgetting/replay_forensics_20260909"
AUDIT = ROOT / "results/recoverable_forgetting/review_20260907/realknow_llama3b_interaction/seed47.json"
CELLS = ((8, "A"), (8, "C"), (32, "A"))
REPEATS = 3
CODE = ("replay_forensics.py", "config.py", "checkpoint.py", "pipeline.py",
        "realknow_memory.py", "facts_memory.py", "review_followup.py",
        "codebook_memory.py", "decode.py", "training/sft.py",
        "training/_batching.py", "training/base.py", "data/realknow.py",
        "data/review_tasks.py", "data/tasks.py", "data/classification.py")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def prepare():
    from .realknow_memory import split_path
    from .checkpoint import has_checkpoint
    if OUT.exists():
        raise FileExistsError(f"Inspect existing campaign before any resubmission: {OUT}")
    audit = json.loads(AUDIT.read_text())
    if audit.get("status") != "complete":
        raise ValueError("reference audit incomplete")
    cfg = ExperimentConfig.from_dict(audit["spec"]["config"])
    checkpoint = resolve(audit["spec"]["checkpoint"])
    if cfg.seed != 47 or cfg.finetune_mode != "lora" or not has_checkpoint(str(checkpoint)):
        raise ValueError("unexpected source or absent checkpoint")
    files = [AUDIT, resolve(audit["spec"]["source"]), resolve(split_path(cfg))]
    files += [checkpoint / n for n in ("adapter_model.safetensors", "adapter_config.json")]
    files += [ROOT / "recoverable_forgetting" / n for n in CODE]
    for p in files:
        if not p.is_file():
            raise FileNotFoundError(p)
    manifest = {"design": "technical_repetition_not_new_scientific_seeds",
                "audit": str(AUDIT), "checkpoint": str(checkpoint),
                "cells": [list(c) for c in CELLS], "repeats": REPEATS,
                "inputs": {str(p): sha(p) for p in files},
                "runs": [{"index": i, "output": str(OUT / f"repeat{i}.json")}
                         for i in range(REPEATS)]}
    atomic_json(OUT / "manifest.json", manifest)
    return manifest


def check_manifest(manifest):
    if manifest["cells"] != [list(c) for c in CELLS] or manifest["repeats"] != REPEATS:
        raise ValueError("unexpected frozen grid")
    for p, digest in manifest["inputs"].items():
        if sha(p) != digest:
            raise ValueError(f"frozen input changed: {p}")


def weight_digest(model):
    """Fingerprint trainable coordinates, including names, shapes and dtype."""
    import torch
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if p.requires_grad:
            h.update(f"{name}|{tuple(p.shape)}|{p.dtype}".encode())
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def run(manifest_path, index):
    import torch
    from . import checkpoint as ckpt
    from .data.realknow import build_qa_task
    from .data.tasks import load_task
    from .data.review_tasks import heldout_interference
    from .facts_memory import _eval_open, _train
    from .pipeline import _eval_new_task, _seed_everything, build_models
    from .realknow_memory import build_realknow_split
    from .review_followup import evaluate

    manifest = json.loads(manifest_path.read_text())
    check_manifest(manifest)
    if not 0 <= index < REPEATS:
        raise ValueError("invalid repeat index")
    output = Path(manifest["runs"][index]["output"])
    # A partial technical repeat cannot silently skip earlier evaluation stages.
    if output.exists():
        previous = json.loads(output.read_text())
        if previous.get("status") == "complete" and previous.get("manifest_sha256") == sha(manifest_path):
            return
        raise FileExistsError(f"Incomplete technical repeat requires explicit inspection: {output}")
    audit = json.loads(Path(manifest["audit"]).read_text())
    original = json.loads(resolve(audit["spec"]["source"]).read_text())
    cfg = ExperimentConfig.from_dict(audit["spec"]["config"])
    _seed_everything(cfg.seed)
    base, ft, trainable, tokenizer = build_models(cfg, separate_full_base=False)
    split = build_realknow_split(base, cfg, tokenizer)
    items = dict(zip("ABC", (split[k] for k in ("acquired", "novice", "disjoint_known"))))
    tasks = {k: build_qa_task("replay_" + k, v) for k, v in items.items()}
    golds = {k: [it["answers"] for it in v] for k, v in items.items()}
    references = {tuple(c["key"]): c for c in audit["cells"]}
    for target in "AB":
        saved = references[("baseline", 0, "none", 1.0)]["evaluation"]["canonical"][target]["items"]
        if [(r["prompt"], r["gold_variants"]) for r in saved] != list(zip(
                [p for p, _ in tasks[target].eval_examples], golds[target])):
            raise ValueError("evaluation identity differs from saved audit")
    interference_train = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    utility = heldout_interference(cfg, interference_train)
    if [list(x) for x in utility.eval_examples[:128]] != audit["spec"]["new_task_examples"]:
        raise ValueError("utility identity differs from saved audit")
    runtime = {"python": platform.python_version(), "host": platform.node(),
               "slurm_job": os.getenv("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(0),
               "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
               "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
               "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
               "versions": {k: importlib.metadata.version(k) for k in
                            ("torch", "transformers", "peft", "safetensors", "datasets")},
               "resolved_model_commit": getattr(trainable.config, "_commit_hash", None),
               "tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()}
    result = {"status": "running", "index": index, "manifest_sha256": sha(manifest_path),
              "config": cfg.to_dict(), "runtime": runtime, "cells": []}
    atomic_json(output, result)
    initial = None
    lr = float((cfg.method_kwargs or {}).get("cm_restudy_lr") or cfg.lr)
    for k, arm in ((0, "none"), *CELLS):
        if not ckpt.load_into(trainable, manifest["checkpoint"]):
            raise RuntimeError("checkpoint reload failed")
        before = weight_digest(trainable)
        initial = before if initial is None else initial
        if before != initial:
            raise ValueError("adapter reload did not restore identical trainable weights")
        seed = cfg.seed + k if k else cfg.seed
        _seed_everything(seed)
        training = _train(trainable, tokenizer, tasks[arm], dataclasses.replace(cfg, lr=lr), k, seed) if k else None
        post_train = weight_digest(trainable)
        targets = "AB" if arm in ("none", "C") else arm
        # Existing generation-only evaluator runs before any likelihood pass.
        direct = {t: _eval_open(ft, tasks[t], cfg) for t in targets}
        scored = {t: evaluate(ft, tasks[t], cfg, golds[t]) for t in targets}
        after = {t: _eval_open(ft, tasks[t], cfg) for t in targets}
        final_hash = weight_digest(trainable)
        if final_hash != post_train:
            raise ValueError("evaluation mutated trainable weights")
        reference = references[("baseline" if not k else "historical", k, arm, 1.0)]
        row = {"k": k, "arm": arm, "shuffle_seed": seed, "training": training,
               "pre_train_hash": before, "post_train_hash": post_train,
               "post_evaluation_hash": final_hash, "generation_before_likelihood": direct,
               "evaluation": scored, "generation_after_likelihood": after,
               "utility": _eval_new_task(ft, utility, cfg),
               "difference_from_audit": {t: scored[t]["means"]["legacy"] - reference[
                   "evaluation"]["canonical"][t]["means"]["legacy"] for t in targets}}
        if k:
            historical = next(c for c in original["restudy"] if c["k"] == k)
            names = {"A": "acquired_direct"} if arm == "A" else {
                "A": "acquired_disjoint", "B": "novice_disjoint"}
            row["difference_from_history"] = {t: scored[t]["means"]["legacy"] - historical[names[t]] for t in targets}
        result["cells"].append(row)
        atomic_json(output, result)
        print(f"repeat={index} completed k={k} arm={arm}", flush=True)
    result["status"] = "complete"
    atomic_json(output, result)


def summarize(manifest_path):
    manifest = json.loads(manifest_path.read_text())
    results = [json.loads(Path(r["output"]).read_text()) if Path(r["output"]).exists() else {}
               for r in manifest["runs"]]
    if any(d.get("status") != "complete" for d in results):
        raise ValueError("all three technical repeats must complete before summarizing")
    expected = [(0, "none"), *CELLS]
    if len(results) != REPEATS or {d.get("index") for d in results} != set(range(REPEATS)):
        raise ValueError("missing or duplicate technical repeat")
    identities = {}
    for d in results:
        if d["manifest_sha256"] != sha(manifest_path) or [(c["k"],c["arm"]) for c in d["cells"]] != expected:
            raise ValueError("wrong manifest or incomplete cells")
        for c in d["cells"]:
            if c["post_train_hash"] != c["post_evaluation_hash"]:
                raise ValueError("evaluation weight mutation")
            for t, e in c["evaluation"].items():
                items = e["items"]
                identity = [(r["prompt"], r["gold_variants"]) for r in items]
                if identities.setdefault(t, identity) != identity:
                    raise ValueError("changed evaluated items across cells or repeats")
                if not items or any(r["legacy"] not in (0,1) for r in items):
                    raise ValueError("missing or invalid item scores")
                if abs(sum(r["legacy"] for r in items)/len(items) - e["means"]["legacy"]) > 1e-8:
                    raise ValueError("incorrect mean")
                for key in ("generation_before_likelihood", "generation_after_likelihood"):
                    if len(c[key][t]["per_item"]) != len(items):
                        raise ValueError("incomplete generation-order comparison")
    summary = {"status": "complete", "interpretation": "technical repetitions of seed47, not independent scientific seeds",
               "cells": []}
    for j, (k, arm) in enumerate(expected):
        cells = [d["cells"][j] for d in results]
        for t in cells[0]["evaluation"]:
            scores = [c["evaluation"][t]["means"]["legacy"] for c in cells]
            summary["cells"].append({"k": k, "arm": arm, "target": t,
                "legacy_per_repeat": scores, "legacy_range": max(scores)-min(scores),
                "distinct_post_train_hashes": len({c["post_train_hash"] for c in cells}),
                "evaluation_order_disagreements": [sum(
                    bool(a) != bool(b) or bool(a) != bool(item["legacy"])
                    for a,b,item in zip(c["generation_before_likelihood"][t]["per_item"],
                        c["generation_after_likelihood"][t]["per_item"],c["evaluation"][t]["items"])) for c in cells],
                "difference_from_audit": [c["difference_from_audit"][t] for c in cells],
                "difference_from_history": [c.get("difference_from_history",{}).get(t) for c in cells]})
    atomic_json(manifest_path.parent / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--manifest", type=Path, default=OUT / "manifest.json")
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(), indent=2))
    elif args.summarize:
        print(json.dumps(summarize(args.manifest), indent=2))
    elif args.index is not None:
        run(args.manifest, args.index)
    else:
        parser.error("select --prepare, --summarize or --index")
