"""DBpedia utility under LoRA-update scaling (adapter-scaling table column).

Eval-only companion to ``format_control``: for each factorial seed, load the
saved ``realknow_interaction_postB`` checkpoint, multiply every ``lora_B``
tensor by s (reloading the checkpoint before each scale), and measure greedy
DBpedia accuracy with the same training-pool probe used for ``b_task_acc``
(``_eval_new_task``: greedy over the task's first 128 eval examples). s=1.0
must reproduce each seed's stored ``b_task_acc`` up to generation batching
noise, and s=0.0 gives the base model's zero-shot accuracy on the same probe.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from .config import ExperimentConfig
from .data.tasks import load_task
from .pipeline import _eval_new_task, _seed_everything, build_models
from . import checkpoint as ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", default="42,43,44,46,47,48,49")
    ap.add_argument("--scales", default="1.0,0.75,0.5,0.25,0.0")
    ap.add_argument("--out", default=(
        "results/recoverable_forgetting/realknow_llama3b_interaction/"
        "realknow_format_control/adapter_scale_dbpedia.json"))
    args = ap.parse_args()

    import torch
    import yaml

    cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    base_cfg = ExperimentConfig.from_dict(cfg_dict)
    seeds = [int(s) for s in args.seeds.split(",")]
    scales = [float(s) for s in args.scales.split(",")]

    _seed_everything(base_cfg.seed)
    _, ft, trainable, _tok = build_models(base_cfg)

    out: dict = {"scales": scales, "n_eval": 128, "seeds": {}}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        cfg = dataclasses.replace(base_cfg, seed=seed)
        task = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
        post_b_dir = ckpt.ckpt_dir(cfg, "realknow_interaction_postB")
        if not ckpt.has_checkpoint(post_b_dir):
            raise RuntimeError(f"missing checkpoint: {post_b_dir}")
        row = {}
        for s in scales:
            if not ckpt.load_into(trainable, post_b_dir):
                raise RuntimeError(f"could not reload: {post_b_dir}")
            n_scaled = 0
            with torch.no_grad():
                for pname, p in trainable.named_parameters():
                    if "lora_B" in pname:
                        p.mul_(s)
                        n_scaled += 1
            assert n_scaled > 0
            acc = _eval_new_task(ft, task, cfg)
            row[f"{s:g}"] = acc
            print(f"seed {seed} scale {s:.2f}: dbpedia={acc:.4f}", flush=True)
        out["seeds"][str(seed)] = row
        out_path.write_text(json.dumps(out, indent=2))
    print(f"done -> {out_path}")


if __name__ == "__main__":
    main()
