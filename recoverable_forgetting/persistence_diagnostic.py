"""Prospective diagnostic grid; synthetic scoring, never human validation."""
from __future__ import annotations
import argparse
import dataclasses
import hashlib
import json
import logging
from pathlib import Path

SEEDS = tuple(range(70, 76))
DEPTHS = (0, 400, 800)
MODELS = ("meta-llama/Llama-3.2-3B", "Qwen/Qwen3-1.7B")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def entities(seed):
    from .data.synthfacts import build_entity_splits
    if seed not in SEEDS:
        raise ValueError("seed outside frozen grid")
    # All entities are disjoint across seeds as well as across A/B/C.
    pool = build_entity_splits(20260908, n_per_split=180)
    start = SEEDS.index(seed) * 30
    return {label: pool[key][start:start + 30] for label, key in
            zip("ABC", ("acquired", "novice", "interference"))}


def make_manifest(root):
    from .config import ExperimentConfig
    root = Path(root).resolve()
    runs = []
    for model in MODELS:
        for seed in SEEDS:
            out = root / model.split("/")[-1].lower() / f"seed{seed}"
            cfg = ExperimentConfig(name="persistence_diagnostic_v1", seed=seed,
                model_name=model, task="dbpedia", n_train_examples=2048,
                seq_len=512, n_train_steps=800, lr=3e-4, batch_size=4,
                grad_accum=2, lora_r=64, lora_alpha=128,
                lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"],
                open_max_new_tokens=32, output_dir=str(out), wandb_mode="disabled")
            runs.append({"config": cfg.to_dict(), "result": str(out / "result.json")})
    tracked = [Path(__file__), Path(__file__).with_name("review_followup.py"),
               Path(__file__).with_name("facts_memory.py"),
               Path(__file__).parent / "data/synthfacts.py",
               Path(__file__).parent / "data/review_tasks.py",
               Path(__file__).parent / "analysis/persistence_diagnostic.py"]
    return {"version": 1, "seeds": list(SEEDS), "depths": list(DEPTHS),
            "fit_seeds": [70, 71, 72], "test_seeds": [73, 74, 75],
            "acquisition_microbatches": 600, "evaluation_view": "record",
            "probe_microbatches": 2, "outcome_microbatches": 8,
            "human_validated": False, "runs": runs,
            "code_sha256": {str(p.resolve()): digest(p) for p in tracked}}


def run(manifest_path, index):
    from .config import ExperimentConfig
    from . import checkpoint as ckpt
    from .data.synthfacts import build_semantic_fact_task
    from .data.tasks import load_task
    from .data.review_tasks import heldout_interference
    from .facts_memory import _train
    from .pipeline import build_models, _seed_everything, _eval_new_task
    from .review_followup import frozen_task, evaluate
    import torch
    manifest = json.loads(Path(manifest_path).read_text())
    for path, fingerprint in manifest["code_sha256"].items():
        if digest(path) != fingerprint:
            raise ValueError(f"Frozen code changed: {path}")
    entry = manifest["runs"][index]
    cfg = ExperimentConfig.from_dict(entry["config"])
    out = Path(entry["result"])
    spec = {"manifest_sha256": digest(manifest_path), "index": index,
            "config": cfg.to_dict()}
    result = {"spec": spec, "status": "running", "stages": {}, "depths": {}}
    if out.exists():
        result = json.loads(out.read_text())
        if result["spec"] != spec:
            raise ValueError("Cannot resume a changed experiment")
        if result["status"] == "complete":
            return
    data = entities(cfg.seed)
    acquisition = build_semantic_fact_task("acquisition", data["A"] + data["C"],
                                          ("acquisition", "acquisition_alt"))
    probe = build_semantic_fact_task("probe_C1", data["C"][:15], "restoration")
    outcome = build_semantic_fact_task("outcome_C2", data["C"][15:], "restoration")
    evals = {k: frozen_task(data[k], "record") for k in "AB"}
    train_prompts = {p for task in (acquisition, probe, outcome) for p, _ in task.sft_examples}
    assert not train_prompts & {p for task in evals.values() for p, _ in task.eval_examples}
    _seed_everything(cfg.seed)
    _, ft, trainable, tokenizer = build_models(cfg, separate_full_base=False)
    task = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    if task.name != "dbpedia":
        raise ValueError("Real DBpedia required")
    utility = heldout_interference(cfg, task)
    result["entities"] = data
    result["runtime"] = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                         "cuda": torch.version.cuda}
    result["utility_prompts"] = utility.eval_examples
    def measure():
        return {"targets": {k: evaluate(ft, t, cfg) for k, t in evals.items()},
                "utility": _eval_new_task(ft, utility, cfg)}
    def save():
        atomic_json(out, result)
    acq_path = str(out.parent / "checkpoints/acquisition")
    if "acquisition" not in result["stages"]:
        if ckpt.has_checkpoint(acq_path):
            raise RuntimeError("Unrecorded acquisition checkpoint; inspect before retry")
        result["stages"]["base"] = measure()
        save()
        _seed_everything(cfg.seed)
        _train(trainable, tokenizer, acquisition, cfg, 600, cfg.seed)
        ckpt.save(trainable, acq_path)
        result["stages"]["acquisition"] = measure()
        save()
    for depth in DEPTHS:
        key = str(depth)
        row = result["depths"].setdefault(key, {})
        path = str(out.parent / f"checkpoints/interference{depth}")
        if "baseline" not in row:
            if not ckpt.load_into(trainable, acq_path):
                raise RuntimeError("Missing acquisition checkpoint")
            _seed_everything(cfg.seed + 10000)
            if depth:
                _train(trainable, tokenizer, task, cfg, depth, cfg.seed + 10000)
            ckpt.save(trainable, path)
            row["baseline"] = measure()
            save()
        for name, training, steps, offset in (("probe", probe, 2, 20000),
                                               ("outcome", outcome, 8, 30000)):
            if name in row:
                continue
            if not ckpt.load_into(trainable, path):
                raise RuntimeError("Missing interference checkpoint")
            _seed_everything(cfg.seed + offset)
            _train(trainable, tokenizer, training, cfg, steps, cfg.seed + offset)
            row[name] = measure()
            save()
            logging.info("seed=%s depth=%s cell=%s complete", cfg.seed, depth, name)
    result["status"] = "complete"
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    run(args.manifest, args.index)
