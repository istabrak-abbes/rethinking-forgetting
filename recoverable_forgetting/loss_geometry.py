"""Frozen local loss-geometry audit on randomized fictional-fact checkpoints.

This is a read-only first-order diagnostic: it computes SFT gradients for A/B/C
and evaluates small, equal-radius parameter displacements along their downhill
directions. It does not train the model or estimate a global loss landscape.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics

from .persistence_diagnostic import atomic_json, digest, entities

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "results/recoverable_forgetting/persistence_diagnostic_20260908"
DEFAULT_OUTPUT = ROOT / "results/recoverable_forgetting/loss_geometry_20260920_v1"
STATES = ("acquisition", "interference800")
ARMS = ("A", "B", "C")
SCALES = (0.0, 0.5, 1.0, 2.0)
PROBE_ENTITIES = 4


def prepare(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> Path:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit folder: {output}")
    source_manifest = source / "manifest.json"
    sm = json.loads(source_manifest.read_text())
    runs = []
    for i, entry in enumerate(sm["runs"]):
        result = Path(entry["result"]).resolve()
        if not result.exists():
            raise FileNotFoundError(result)
        runs.append({"source_index": i, "result": str(result),
                     "output": str(output / f"run{i:02d}.json"),
                     "config": entry["config"]})
    tracked = [Path(__file__), Path(__file__).with_name("persistence_diagnostic.py"),
               Path(__file__).parent / "data/synthfacts.py",
               Path(__file__).parent / "training/_batching.py",
               Path(__file__).parent / "pipeline.py",
               Path(__file__).parent / "checkpoint.py"]
    manifest = {
        "version": 1,
        "estimand": "per-seed full-set token-mean SFT gradient cosine among A/B/C; held-out loss change along equal-radius negative-gradient directions",
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": digest(source_manifest),
        "states": list(STATES), "arms": list(ARMS),
        "displacement_scales_of_lr_times_norm_grad_C": list(SCALES),
        "probe_entities_per_arm": PROBE_ENTITIES,
        "models": sorted({x["config"]["model_name"] for x in runs}),
        "seeds": sorted({x["config"]["seed"] for x in runs}),
        "runs": runs,
        "interpretation_limits": "Local read-only gradient geometry on constructed fictional facts; not a global landscape, trained recovery, causal mediation, or evidence for an unchanged representation.",
        "code_sha256": {str(p.resolve()): digest(p) for p in tracked},
    }
    output.mkdir(parents=True)
    atomic_json(output / "manifest.json", manifest)
    return output / "manifest.json"


def _batch_examples(examples, tokenizer, cfg, device, batch_size=4):
    import torch
    pad = tokenizer.pad_token_id
    eos = tokenizer.eos_token_id
    for start in range(0, len(examples), batch_size):
        rows = []
        for prompt, completion in examples[start:start + batch_size]:
            p = tokenizer(prompt, add_special_tokens=True).input_ids
            c = tokenizer(completion, add_special_tokens=False).input_ids
            if eos is not None and (not c or c[-1] != eos):
                c = c + [eos]
            ids = (p + c)[:cfg.seq_len]
            labels = ([-100] * len(p) + c)[:cfg.seq_len]
            if len(ids) < 2 or not any(v != -100 for v in labels[1:]):
                raise ValueError("Example has no scoreable answer tokens")
            rows.append((ids, labels))
        width = max(len(x[0]) for x in rows)
        ids = torch.tensor([x[0] + [pad] * (width-len(x[0])) for x in rows], device=device)
        labels = torch.tensor([x[1] + [-100] * (width-len(x[1])) for x in rows], device=device)
        attn = torch.tensor([[1] * len(x[0]) + [0] * (width-len(x[0])) for x in rows], device=device)
        yield ids, labels, attn


def _batch_loss(model, batch):
    import torch.nn.functional as F
    ids, labels, attn = batch
    logits = model(input_ids=ids, attention_mask=attn, use_cache=False).logits[:, :-1]
    target = labels[:, 1:]
    loss_sum = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                               target.reshape(-1), ignore_index=-100, reduction="sum")
    count = int((target != -100).sum().item())
    return loss_sum, count


def _loss_and_grad(model, tokenizer, examples, cfg):
    import torch
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.grad = None
    total, count = 0.0, 0
    model.eval()
    for batch in _batch_examples(examples, tokenizer, cfg, next(model.parameters()).device):
        loss, n = _batch_loss(model, batch)
        loss.backward()
        total += float(loss.detach().cpu())
        count += n
    if count == 0:
        raise ValueError("Empty token count")
    grads = []
    for p in trainable:
        if p.grad is None:
            grads.append(torch.zeros_like(p, dtype=torch.float32))
        else:
            p.grad.div_(count)
            grads.append(p.grad.detach().float().clone())
            p.grad = None
    norm = math.sqrt(sum(float((g*g).sum().cpu()) for g in grads))
    return total / count, grads, norm


def _mean_loss(model, tokenizer, examples, cfg):
    import torch
    total, count = 0.0, 0
    model.eval()
    with torch.inference_mode():
        for batch in _batch_examples(examples, tokenizer, cfg, next(model.parameters()).device):
            loss, n = _batch_loss(model, batch)
            total += float(loss.cpu())
            count += n
    return total / count


def _dot(a, b):
    return sum(float((x*y).sum().cpu()) for x, y in zip(a, b))


def _cosine(a, b, an, bn):
    return _dot(a, b) / max(an * bn, 1e-30)


def run(manifest_path: Path, index: int) -> dict:
    import torch
    from . import checkpoint as ckpt
    from .config import ExperimentConfig
    from .data.synthfacts import build_semantic_fact_task
    from .pipeline import build_models

    manifest_path = manifest_path.resolve()
    m = json.loads(manifest_path.read_text())
    for path, sha in m["code_sha256"].items():
        if digest(path) != sha:
            raise ValueError(f"Code changed since protocol freeze: {path}")
    if digest(m["source_manifest"]) != m["source_manifest_sha256"]:
        raise ValueError("Source manifest changed")
    entry = m["runs"][index]
    out = Path(entry["output"])
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    source = json.loads(Path(entry["result"]).read_text())
    if source.get("status") != "complete" or source["spec"]["index"] != entry["source_index"]:
        raise ValueError("Source run incomplete or index mismatch")
    if source["spec"]["config"] != entry["config"]:
        raise ValueError("Source config mismatch")
    cfg = ExperimentConfig.from_dict(entry["config"])
    split = entities(cfg.seed)
    tasks = {arm: build_semantic_fact_task(f"geometry_{arm}", split[arm], "restoration")
             for arm in ARMS}
    # Four held-out entities (16 facts) per arm are fixed before checkpoint scoring.
    probe_examples = {}
    for arm, task in tasks.items():
        probe_examples[arm] = task.sft_examples[:PROBE_ENTITIES * 4]

    _, _, model, tok = build_models(cfg, separate_full_base=False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("Expected trainable LoRA parameters")
    result = {"status": "running", "model": cfg.model_name, "seed": cfg.seed,
              "source_result": entry["result"], "manifest_sha256": digest(manifest_path),
              "runtime": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                          "cuda": torch.version.cuda},
              "states": {}, "probe_entities_per_arm": PROBE_ENTITIES,
              "probe_item_indices": {a: list(range(PROBE_ENTITIES * 4)) for a in ARMS}}

    for state in STATES:
        path = Path(entry["result"]).parent / "checkpoints" / state
        if not ckpt.has_checkpoint(str(path)) or not ckpt.load_into(model, str(path)):
            raise FileNotFoundError(f"Missing source checkpoint {path}")
        losses, gradients, norms = {}, {}, {}
        for arm, task in tasks.items():
            losses[arm], gradients[arm], norms[arm] = _loss_and_grad(
                model, tok, task.sft_examples, cfg)
        cosines = {"A_B": _cosine(gradients["A"], gradients["B"], norms["A"], norms["B"]),
                   "A_C": _cosine(gradients["A"], gradients["C"], norms["A"], norms["C"]),
                   "B_C": _cosine(gradients["B"], gradients["C"], norms["B"], norms["C"]),
                   "C_A_minus_C_B": _cosine(gradients["C"], gradients["A"], norms["C"], norms["A"])
                                   - _cosine(gradients["C"], gradients["B"], norms["C"], norms["B"])}
        baseline_probe = {a: _mean_loss(model, tok, ex, cfg) for a, ex in probe_examples.items()}
        radius = cfg.lr * norms["C"]
        baseline_params = [p.detach().clone() for p in trainable]
        profiles = {}
        for direction_name in ARMS:
            direction_norm = norms[direction_name]
            if direction_norm <= 1e-30:
                raise ValueError(f"Zero gradient for {direction_name} at {state}")
            direction = [g / direction_norm for g in gradients[direction_name]]
            row = []
            for scale in SCALES:
                deltas = [-radius * scale * v for v in direction]
                with torch.no_grad():
                    for p, base, delta in zip(trainable, baseline_params, deltas):
                        p.copy_(base + delta.to(dtype=p.dtype))
                point = {a: _mean_loss(model, tok, ex, cfg)
                         for a, ex in probe_examples.items()}
                with torch.no_grad():
                    for p, base in zip(trainable, baseline_params):
                        p.copy_(base)
                row.append({"scale": scale, "losses": point,
                            "delta_from_baseline": {a: point[a] - baseline_probe[a]
                                                    for a in ARMS}})
            profiles[direction_name] = row
        result["states"][state] = {
            "full_set_token_mean_loss": losses,
            "full_set_gradient_l2_norm": norms,
            "gradient_cosine": cosines,
            "equal_displacement_radius": radius,
            "displacement_definition": "scale * cfg.lr * ||g_C||_2; direction is unit-normalized negative full-set gradient of named arm",
            "probe_baseline_loss": baseline_probe,
            "directional_profiles": profiles,
        }
        del gradients
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result["status"] = "complete"
    atomic_json(out, result)
    return result


def summarize(manifest_path: Path) -> dict:
    m = json.loads(Path(manifest_path).read_text())
    by_seed, missing = [], []
    for entry in m["runs"]:
        path = Path(entry["output"])
        if not path.exists():
            missing.append(entry["config"]["seed"])
            continue
        d = json.loads(path.read_text())
        if d.get("status") != "complete" or d.get("manifest_sha256") != digest(manifest_path):
            raise ValueError(f"Invalid output {path}")
        for state, data in d["states"].items():
            by_seed.append({"model": d["model"], "seed": d["seed"], "state": state,
                            "gradient_cosine": data["gradient_cosine"],
                            "gradient_norms": data["full_set_gradient_l2_norm"],
                            "losses": data["full_set_token_mean_loss"],
                            "C_direction_probe_delta_A": [x["delta_from_baseline"]["A"]
                                for x in data["directional_profiles"]["C"]],
                            "C_direction_probe_delta_B": [x["delta_from_baseline"]["B"]
                                for x in data["directional_profiles"]["C"]],
                            "C_direction_probe_delta_C": [x["delta_from_baseline"]["C"]
                                for x in data["directional_profiles"]["C"]]})
    out = {"status": "incomplete" if missing else "complete", "missing_seeds": missing,
           "scales": list(SCALES), "per_seed": by_seed}
    if not missing:
        out["aggregate"] = {}
        for model in sorted({x["model"] for x in by_seed}):
            out["aggregate"][model] = {}
            for state in STATES:
                rows = [x for x in by_seed if x["model"] == model and x["state"] == state]
                agg = {}
                for key in rows[0]["gradient_cosine"]:
                    vals = [x["gradient_cosine"][key] for x in rows]
                    agg[key] = {"mean": statistics.mean(vals), "sd": statistics.stdev(vals),
                                "n_seeds": len(vals)}
                for metric in ("A", "B", "C"):
                    vals = [x["C_direction_probe_delta_" + metric] for x in rows]
                    agg["C_direction_delta_" + metric] = [
                        {"mean": statistics.mean([v[i] for v in vals]),
                         "sd": statistics.stdev([v[i] for v in vals]), "n_seeds": len(rows)}
                        for i in range(len(SCALES))]
                out["aggregate"][model][state] = agg
    atomic_json(Path(manifest_path).parent / "summary.json", out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        print(prepare(args.source, args.output))
    elif args.summarize:
        print(json.dumps(summarize(args.manifest), indent=2))
    else:
        run(args.manifest, args.index)
