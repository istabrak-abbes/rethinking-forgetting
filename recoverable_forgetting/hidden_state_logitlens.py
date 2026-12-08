"""Frozen, read-only logit-lens audit of randomized fictional-fact checkpoints.

This does not train probes. It reads gold-answer token likelihoods from the
unembedding applied to intermediate decoder states, using the existing
randomized acquisition experiment and its saved checkpoints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from .persistence_diagnostic import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "results/recoverable_forgetting/persistence_diagnostic_20260908"
DEFAULT_OUTPUT = ROOT / "results/recoverable_forgetting/hidden_state_logitlens_20260920_v4"
STATES = ("acquisition", "interference400", "interference800")
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def prepare(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> Path:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing probe folder: {output}")
    source_manifest = source / "manifest.json"
    m = json.loads(source_manifest.read_text())
    entries = []
    for i, run in enumerate(m["runs"]):
        result_path = Path(run["result"]).resolve()
        if not result_path.exists():
            raise FileNotFoundError(result_path)
        entries.append({"source_index": i, "result": str(result_path),
                        "output": str(output / f"run{i:02d}.json"),
                        "config": run["config"]})
    manifest = {
        "version": 1,
        "question": "Does randomized acquisition remain linearly readable from intermediate residual states after interference?",
        "estimand": "within-seed acquired-minus-withheld mean gold-answer token log probability under the fixed unembedding",
        "states": list(STATES),
        "block_fractions": list(FRACTIONS),
        "primary_state": "interference800",
        "primary_layer_fraction": 0.5,
        "models": sorted({x["config"]["model_name"] for x in entries}),
        "seeds": sorted({x["config"]["seed"] for x in entries}),
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": digest(source_manifest),
        "runs": entries,
        "scoring": "teacher-forced mean token log probability; prompt tokenization and leading-space answer tokenization match the original likelihood audit; no fine-tuned probe or fitted parameters",
        "limitations": "A positive logit-lens result shows linear readout by the model's own unembedding, not behavioral accessibility or an unchanged representation. A null result does not show absence of information.",
        "code_sha256": {str(Path(__file__).resolve()): digest(__file__)},
    }
    output.mkdir(parents=True)
    atomic_json(output / "manifest.json", manifest)
    return output / "manifest.json"


def _layer_ids(n_layers: int) -> list[int]:
    if n_layers < 2:
        raise ValueError("Expected at least two decoder blocks")
    return sorted({int(round(f * (n_layers - 1))) for f in FRACTIONS})


def _answer_scores(model, tokenizer, records, seq_len: int, batch_size: int = 2):
    """Return per-item mean-token log-probability at selected block readouts."""
    import torch

    raw = model
    base = raw.get_base_model() if hasattr(raw, "get_base_model") else raw
    decoder = getattr(base, "model", None)
    if decoder is None or not hasattr(decoder, "layers") or not hasattr(decoder, "norm"):
        raise TypeError(f"Unsupported decoder layout: {type(base).__name__}")
    blocks = decoder.layers
    ids = _layer_ids(len(blocks))
    layers = {f"block_{i}_of_{len(blocks)-1}": i for i in ids}
    norm, lm_head = decoder.norm, base.lm_head
    device = next(raw.parameters()).device
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    results = []
    final_hidden_max_abs_error = 0.0
    was_training = raw.training
    raw.eval()

    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        batch_results = [{"layers": {}} for _ in batch]
        encoded = []
        for row in batch:
            prompt_ids = tokenizer(row["prompt"], add_special_tokens=True).input_ids
            answer_ids = tokenizer(" " + row["gold"], add_special_tokens=False).input_ids
            if not prompt_ids or not answer_ids or len(prompt_ids) + len(answer_ids) > seq_len:
                raise ValueError("Empty or overlength prompt-answer pair; no truncation allowed")
            encoded.append((prompt_ids + answer_ids, len(prompt_ids), answer_ids))
        width = max(len(ids_) for ids_, _, _ in encoded)
        input_ids = torch.tensor([ids_ + [pad] * (width-len(ids_))
                                  for ids_, _, _ in encoded], device=device)
        attn = torch.tensor([[1] * len(ids_) + [0] * (width-len(ids_))
                             for ids_, _, _ in encoded], device=device)
        captured = {}
        handles = []
        for name, block_index in layers.items():
            def save_output(_module, _inputs, output, key=name):
                captured[key] = output[0] if isinstance(output, tuple) else output
            handles.append(blocks[block_index].register_forward_hook(save_output))
        try:
            with torch.inference_mode():
                forward = raw(input_ids=input_ids, attention_mask=attn, use_cache=False,
                              output_hidden_states=True, return_dict=True)
                last_name = max(layers, key=layers.get)
                hidden_error = float((norm(captured[last_name]) - forward.hidden_states[-1])
                                     .abs().max().float().cpu())
                final_hidden_max_abs_error = max(final_hidden_max_abs_error, hidden_error)
                model_log_probs = torch.log_softmax(forward.logits[:, :-1, :].float(), dim=-1)
                for i, (_ids, prompt_len, answer_ids) in enumerate(encoded):
                    positions = torch.arange(prompt_len-1, prompt_len+len(answer_ids)-1,
                                             device=device)
                    targets = torch.tensor(answer_ids, device=device)
                    score = model_log_probs[i, positions, :].gather(1, targets[:, None]).mean()
                    batch_results[i]["direct_model_mean_token_logprob"] = float(score.cpu())
                for name, hidden in captured.items():
                    # Use same-forward logits for the final block. Recomputing
                    # the unembedding on a compact token matrix can select a
                    # different bfloat16 GEMM kernel and shift rounding slightly.
                    if layers[name] == max(layers.values()):
                        for i, (_ids, prompt_len, answer_ids) in enumerate(encoded):
                            positions = torch.arange(prompt_len-1, prompt_len+len(answer_ids)-1,
                                                     device=device)
                            targets = torch.tensor(answer_ids, device=device)
                            score = model_log_probs[i, positions, :].gather(1, targets[:, None]).mean()
                            batch_results[i]["layers"][name] = float(score.cpu())
                        continue
                    positions_by_item = []
                    for i, (_ids, prompt_len, answer_ids) in enumerate(encoded):
                        positions = torch.arange(prompt_len-1, prompt_len+len(answer_ids)-1,
                                                 device=device)
                        positions_by_item.append((positions, torch.tensor(answer_ids, device=device)))
                    selected = torch.cat([hidden[i].index_select(0, positions)
                                          for i, (positions, _) in enumerate(positions_by_item)], dim=0)
                    logits = lm_head(norm(selected)).float()
                    log_probs = torch.log_softmax(logits, dim=-1)
                    offset = 0
                    for i, (positions, targets) in enumerate(positions_by_item):
                        stop = offset + len(targets)
                        score = log_probs[offset:stop].gather(1, targets[:, None]).mean()
                        batch_results[i]["layers"][name] = float(score.cpu())
                        offset = stop
        finally:
            for handle in handles:
                handle.remove()
        results.extend(batch_results)
    raw.train(was_training)
    return layers, results, final_hidden_max_abs_error


def run(manifest_path: Path, index: int) -> dict:
    import torch
    from . import checkpoint as ckpt
    from .config import ExperimentConfig
    from .pipeline import build_models

    manifest_path = manifest_path.resolve()
    m = json.loads(manifest_path.read_text())
    for path, sha in m["code_sha256"].items():
        if digest(path) != sha:
            raise ValueError(f"Probe code changed since protocol freeze: {path}")
    if digest(m["source_manifest"]) != m["source_manifest_sha256"]:
        raise ValueError("Source experiment manifest changed")
    entry = m["runs"][index]
    out = Path(entry["output"])
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite probe output: {out}")
    d = json.loads(Path(entry["result"]).read_text())
    if d.get("status") != "complete" or d["spec"]["manifest_sha256"] != m["source_manifest_sha256"]:
        raise ValueError("Source result is incomplete or not from the frozen design")
    if d["spec"]["config"] != entry["config"] or d["spec"]["index"] != entry["source_index"]:
        raise ValueError("Source result/config mismatch")
    cfg = ExperimentConfig.from_dict(entry["config"])
    _, ft, model, tok = build_models(cfg, separate_full_base=False)
    outputs = {"status": "running", "seed": cfg.seed, "model": cfg.model_name,
               "source_result": entry["result"], "source_manifest_sha256": m["source_manifest_sha256"],
               "probe_manifest_sha256": digest(manifest_path),
               "source_gpu": d.get("runtime", {}).get("gpu"),
               "runtime": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                           "cuda": torch.version.cuda}, "states": {}}
    root = Path(entry["result"]).parent
    all_ids = {}
    for state in STATES:
        ckpt_path = root / "checkpoints" / state
        if not ckpt.has_checkpoint(str(ckpt_path)):
            raise FileNotFoundError(ckpt_path)
        if not ckpt.load_into(model, str(ckpt_path)):
            raise RuntimeError(f"Could not load {ckpt_path}")
        items = []
        for arm in ("A", "B"):
            ref = d["stages"]["acquisition"]["targets"][arm]["items"]
            for row in ref:
                items.append({"arm": arm, "item_index": row["item_index"],
                              "prompt": row["prompt"], "gold": row["gold_variants"][0],
                              "prompt_sha256": row["prompt_sha256"]})
        layer_map, scores, hidden_error = _answer_scores(model, tok, items, cfg.seq_len)
        if hidden_error > 1e-3:
            raise ValueError(f"Normalized final hook differs from model final hidden state by {hidden_error:.4g}")
        all_ids[state] = layer_map
        if state == "acquisition":
            reference = d["stages"]["acquisition"]["targets"]
        else:
            depth = state.removeprefix("interference")
            reference = d["depths"][depth]["baseline"]["targets"]
        final_layer = max(layer_map, key=layer_map.get)
        max_direct_error = max(abs(score["direct_model_mean_token_logprob"] -
                                   reference[row["arm"]]["items"][row["item_index"]]["primary_gold_mean_token_logprob"])
                               for row, score in zip(items, scores))
        max_lens_error = max(abs(score["layers"][final_layer] - score["direct_model_mean_token_logprob"])
                             for score in scores)
        if max_lens_error > 1e-2:
            raise ValueError(f"Final logit-lens readout differs from direct model logits by {max_lens_error:.4g}")
        outputs["states"][state] = {"layers": layer_map,
            "hook_vs_model_final_hidden_max_abs_error": hidden_error,
            "saved_likelihood_max_abs_error": max_direct_error,
            "final_readout_max_abs_error": max_lens_error,
            "items": [{**row, **score} for row, score in zip(items, scores)]}
    if len({json.dumps(v, sort_keys=True) for v in all_ids.values()}) != 1:
        raise RuntimeError("Layer readout definitions changed across states")
    outputs["status"] = "complete"
    atomic_json(out, outputs)
    return outputs


def summarize(manifest_path: Path) -> dict:
    m = json.loads(Path(manifest_path).read_text())
    rows, missing = [], []
    for entry in m["runs"]:
        path = Path(entry["output"])
        if not path.exists():
            missing.append(entry["config"]["seed"])
            continue
        d = json.loads(path.read_text())
        if (d.get("status") != "complete" or
                d["source_manifest_sha256"] != m["source_manifest_sha256"] or
                d["probe_manifest_sha256"] != digest(manifest_path)):
            raise ValueError(f"Invalid/incomplete probe result: {path}")
        for state, data in d["states"].items():
            if (data["hook_vs_model_final_hidden_max_abs_error"] > 1e-3 or
                    data["final_readout_max_abs_error"] > 1e-2):
                raise ValueError(f"Internal readout consistency check failed: {path} / {state}")
            for layer in data["layers"]:
                by_arm = {arm: [x["layers"][layer] for x in data["items"] if x["arm"] == arm]
                          for arm in ("A", "B")}
                if any(len(v) != 120 for v in by_arm.values()):
                    raise ValueError("Unexpected item count")
                rows.append({"model": d["model"], "seed": d["seed"], "state": state,
                             "layer": layer, "n_A": len(by_arm["A"]), "n_B": len(by_arm["B"]),
                             "A_mean": statistics.mean(by_arm["A"]),
                             "B_mean": statistics.mean(by_arm["B"]),
                             "acquired_minus_withheld": statistics.mean(by_arm["A"]) - statistics.mean(by_arm["B"])})
    out = {"status": "incomplete" if missing else "complete", "missing_seeds": missing,
           "source_manifest_sha256": m["source_manifest_sha256"], "per_seed": rows}
    if not missing:
        models = sorted({x["model"] for x in rows})
        out["aggregate"] = {}
        for model in models:
            out["aggregate"][model] = {}
            for state in STATES:
                layer_names = [x["layer"] for x in rows if x["model"] == model and x["state"] == state]
                for layer in dict.fromkeys(layer_names):
                    vals = [x["acquired_minus_withheld"] for x in rows
                            if x["model"] == model and x["state"] == state and x["layer"] == layer]
                    out["aggregate"][model].setdefault(state, {})[layer] = {
                        "mean": statistics.mean(vals), "sd": statistics.stdev(vals),
                        "n_seeds": len(vals)}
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
