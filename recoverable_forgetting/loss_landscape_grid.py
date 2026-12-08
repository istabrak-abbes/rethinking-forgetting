"""Read-only 2-D local loss slices on randomized fictional-fact checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from .persistence_diagnostic import atomic_json, digest
from .loss_geometry import _loss_and_grad, _mean_loss, entities

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "results/recoverable_forgetting/persistence_diagnostic_20260908"
DEFAULT_OUTPUT = ROOT / "results/recoverable_forgetting/loss_landscape_grid_20260920_v1"
AXIS = tuple(-2.0 + 0.5 * i for i in range(9))
ARMS = ("A", "B")
STATE = "interference800"
PROBE_ENTITIES = 4


def prepare(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> Path:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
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
    tracked = [Path(__file__), Path(__file__).with_name("loss_geometry.py"),
               Path(__file__).with_name("persistence_diagnostic.py"),
               Path(__file__).parent / "data/synthfacts.py",
               Path(__file__).parent / "training/_batching.py",
               Path(__file__).parent / "pipeline.py",
               Path(__file__).parent / "checkpoint.py"]
    manifest = {
        "version": 1,
        "question": "In the local post-interference loss slice, does a shared C-restudy direction and an orthogonal A-vs-B direction reveal distinct target-loss geometry?",
        "estimand": "probe token-mean SFT loss on A and B across a sampled 2-D plane in trainable-parameter space",
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": digest(source_manifest),
        "state": STATE,
        "axes": {"x": "negative unit full-set gradient direction for C",
                 "y": "negative normalized component of g_A-g_B orthogonal to g_C; positive y locally favors A loss reduction over B"},
        "grid_coordinates": list(AXIS),
        "radius": "eta * ||g_C||_2, eta=cfg.lr=3e-4; x/y coordinates are multiples of this radius",
        "probe": "first four generated entities (16 facts) per A/B set, fixed by the frozen seed split",
        "models": sorted({x["config"]["model_name"] for x in runs}),
        "seeds": sorted({x["config"]["seed"] for x in runs}),
        "runs": runs,
        "limits": "Local 2-D parameter slice only; not a global landscape, optimizer trajectory, loss barrier between trained minima, or causal mediation test.",
        "code_sha256": {str(p.resolve()): digest(p) for p in tracked},
    }
    output.mkdir(parents=True)
    atomic_json(output / "manifest.json", manifest)
    return output / "manifest.json"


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
    output = Path(entry["output"])
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    source = json.loads(Path(entry["result"]).read_text())
    if (source.get("status") != "complete" or source["spec"]["index"] != entry["source_index"]
            or source["spec"]["config"] != entry["config"]):
        raise ValueError("Source run/config mismatch")
    cfg = ExperimentConfig.from_dict(entry["config"])
    split = entities(cfg.seed)
    tasks = {arm: build_semantic_fact_task(f"landscape_{arm}", split[arm], "restoration")
             for arm in ("A", "B", "C")}
    probes = {arm: tasks[arm].sft_examples[:PROBE_ENTITIES * 4] for arm in ARMS}
    _, _, model, tokenizer = build_models(cfg, separate_full_base=False)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("Expected trainable LoRA parameters")
    checkpoint = Path(entry["result"]).parent / "checkpoints" / STATE
    if not ckpt.has_checkpoint(str(checkpoint)) or not ckpt.load_into(model, str(checkpoint)):
        raise FileNotFoundError(checkpoint)

    losses, grads, norms = {}, {}, {}
    for arm in ("A", "B", "C"):
        losses[arm], grads[arm], norms[arm] = _loss_and_grad(
            model, tokenizer, tasks[arm].sft_examples, cfg)
    # X points downhill on C. Y points downhill on A relative to B and is
    # orthogonalized against X, so both axes have unit norm and are orthogonal.
    xdir = [-g / norms["C"] for g in grads["C"]]
    diff = [ga - gb for ga, gb in zip(grads["A"], grads["B"])]
    projection = sum(float((u*v).sum().cpu()) for u, v in zip(diff, xdir))
    yraw = [v - projection*u for v, u in zip(diff, xdir)]
    ynorm = (sum(float((v*v).sum().cpu()) for v in yraw)) ** 0.5
    ratio = ynorm / max(norms["C"], 1e-30)
    if ynorm <= 1e-8:
        raise ValueError("A-vs-B selective gradient component is degenerate")
    ydir = [-v / ynorm for v in yraw]
    radius = cfg.lr * norms["C"]
    base_params = [p.detach().clone() for p in params]
    origin = {arm: _mean_loss(model, tokenizer, probes[arm], cfg) for arm in ARMS}
    # Nested [y][x] arrays. Record absolute and origin-relative probe losses.
    abs_grid = {arm: [] for arm in ARMS}
    delta_grid = {arm: [] for arm in ARMS}
    for y in AXIS:
        abs_row = {arm: [] for arm in ARMS}
        delta_row = {arm: [] for arm in ARMS}
        for x in AXIS:
            with torch.no_grad():
                for p, base, vx, vy in zip(params, base_params, xdir, ydir):
                    offset = radius * (x*vx + y*vy)
                    p.copy_(base + offset.to(dtype=p.dtype))
            scores = {arm: _mean_loss(model, tokenizer, probes[arm], cfg) for arm in ARMS}
            with torch.no_grad():
                for p, base in zip(params, base_params):
                    p.copy_(base)
            for arm in ARMS:
                abs_row[arm].append(scores[arm])
                delta_row[arm].append(scores[arm] - origin[arm])
        for arm in ARMS:
            abs_grid[arm].append(abs_row[arm])
            delta_grid[arm].append(delta_row[arm])
    result = {
        "status": "complete", "model": cfg.model_name, "seed": cfg.seed,
        "source_result": entry["result"], "checkpoint": str(checkpoint),
        "manifest_sha256": digest(manifest_path), "state": STATE,
        "runtime": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                    "cuda": torch.version.cuda},
        "full_set_token_mean_losses": losses,
        "full_set_gradient_norms": norms,
        "direction_definition": {"x": "-g_C/||g_C||", "y": "-(g_A-g_B)_perp_C/||(g_A-g_B)_perp_C||",
                                 "selective_component_to_shared_norm_ratio": ratio},
        "radius": radius, "origin_probe_losses": origin,
        "probe_items_per_arm": PROBE_ENTITIES * 4,
        "grid_x": list(AXIS), "grid_y": list(AXIS),
        "probe_loss_absolute": abs_grid, "probe_loss_change_from_origin": delta_grid,
    }
    atomic_json(output, result)
    return result


def summarize(manifest_path: Path) -> dict:
    manifest_path = Path(manifest_path).resolve()
    m = json.loads(manifest_path.read_text())
    complete, missing = [], []
    for entry in m["runs"]:
        path = Path(entry["output"])
        if not path.exists():
            missing.append(entry["config"]["seed"])
            continue
        d = json.loads(path.read_text())
        if d.get("status") != "complete" or d.get("manifest_sha256") != digest(manifest_path):
            raise ValueError(f"Invalid result {path}")
        complete.append(d)
    out = {"status": "incomplete" if missing else "complete", "missing_seeds": missing,
           "grid_x": list(AXIS), "grid_y": list(AXIS), "runs": len(complete), "aggregate": {}}
    if not missing:
        for model in sorted({d["model"] for d in complete}):
            out["aggregate"][model] = {}
            model_runs = [d for d in complete if d["model"] == model]
            for arm in ARMS:
                arrays = [[d["probe_loss_change_from_origin"][arm][j][i]
                           for d in model_runs] for j in range(len(AXIS))
                          for i in range(len(AXIS))]
                means, sds = [], []
                for vals in arrays:
                    means.append(statistics.mean(vals))
                    sds.append(statistics.stdev(vals))
                n = len(AXIS)
                out["aggregate"][model][arm] = {
                    "mean_delta_loss": [means[j*n:(j+1)*n] for j in range(n)],
                    "sd_delta_loss": [sds[j*n:(j+1)*n] for j in range(n)],
                    "mean_selective_component_ratio": statistics.mean(
                        d["direction_definition"]["selective_component_to_shared_norm_ratio"]
                        for d in model_runs),
                    "sd_selective_component_ratio": statistics.stdev(
                        d["direction_definition"]["selective_component_to_shared_norm_ratio"]
                        for d in model_runs),
                    "n_seeds": len(model_runs),
                }
    atomic_json(manifest_path.parent / "summary.json", out)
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
