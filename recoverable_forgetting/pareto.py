"""Plasticity–retention Pareto trace over training checkpoints.

For a cell trained with ``method_kwargs={'save_ckpt_every': k}``, evaluate
every ``step_<k>`` snapshot plus the final adapter on (a) greedy new-task
accuracy, (b) probe retention (greedy accuracy and best-of-16 reach at T=1),
and (c) the exact mean per-token KL(pi_ckpt || pi_base) at the probes' gold
positions.  This yields the full plasticity–retention curve, so methods can be
compared at tightly matched new-task accuracy or at matched KL to base, and
"early stopping" becomes a point read directly off the curve rather than a
separate method.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np

from .config import ExperimentConfig
from .data.probes import load_probes
from .data.tasks import load_task
from .pipeline import _eval_new_task, _seed_everything, build_models, output_path
from .probe_eval import EvalEngine

logger = logging.getLogger("recoverable_forgetting.pareto")


def _kl_to_base(trainable, tok, texts, device, max_tokens: int = 512) -> float:
    """Mean full-vocab KL(pi_adapter || pi_base) at the gold positions of
    ``texts`` = [(prompt, gold)].  Exact (no estimator); float32 softmaxes are
    taken only at the few gold positions."""
    import torch
    import torch.nn.functional as F

    kls = []
    was_training = trainable.training
    trainable.eval()
    for prompt, gold in texts:
        enc = tok(prompt + str(gold), return_tensors="pt", truncation=True,
                  max_length=max_tokens).to(device)
        plen = len(tok(prompt)["input_ids"])
        ids = enc.input_ids
        if ids.shape[1] <= plen:
            continue
        with torch.no_grad():
            ft_logits = trainable(input_ids=ids).logits[0, plen - 1:-1]
            with trainable.disable_adapter():
                base_logits = trainable(input_ids=ids).logits[0, plen - 1:-1]
        lp = F.log_softmax(ft_logits.float(), dim=-1)
        rp = F.log_softmax(base_logits.float(), dim=-1)
        kls.append(float((lp.exp() * (lp - rp)).sum(-1).mean()))
    if was_training:
        trainable.train()
    return float(np.mean(kls)) if kls else float("nan")


def run_pareto(cfg: ExperimentConfig, force: bool = False) -> Dict:
    out_path = Path(cfg.output_dir) / "pareto" / f"{cfg.slug.replace('/', '__')}.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    t0 = time.time()
    _seed_everything(cfg.seed)
    res_path = output_path(cfg)
    if not res_path.exists():
        raise SystemExit(f"no run result at {res_path} — train the cell first")
    keep_idx = json.loads(res_path.read_text()).get("keep_idx")
    if keep_idx is None:
        raise SystemExit("result JSON has no keep_idx — retrain with current code")

    probes = []
    for p in cfg.probes:
        probes.extend(load_probes(p, n=cfg.n_probe_examples, seed=cfg.seed))
    task = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    base_w, ft_w, trainable, tok = build_models(cfg)
    if not hasattr(trainable, "disable_adapter"):
        raise SystemExit("pareto needs a LoRA/PEFT model (disable_adapter)")
    device = next(trainable.parameters()).device
    from . import checkpoint as ckpt
    final_dir = ckpt.ckpt_dir(cfg)
    if not ckpt.has_checkpoint(final_dir):
        raise SystemExit(f"no final adapter at {final_dir}")
    steps = sorted(glob.glob(ckpt.ckpt_dir(cfg, "step_*")),
                   key=lambda p: int(p.rsplit("_", 1)[1]))

    engine = EvalEngine(cfg)
    # probe subset: kept (base-correct) + open-verifiable, capped for tractability
    idx = [i for i in keep_idx if probes[i].open_verifier() is not None]
    rng = np.random.default_rng(cfg.seed)
    cap = int(cfg.method_kwargs.get("pareto_max_probes", 128))
    if len(idx) > cap:
        idx = sorted(rng.choice(idx, cap, replace=False).tolist())
    prompts = {i: engine._fmt(ft_w, probes[i]) for i in idx}
    kl_texts = [(prompts[i], probes[i].gold) for i in idx[:64]]

    def eval_ckpt(tag) -> Dict:
        greedy_hits, reach_hits = [], []
        for i in idx:
            v = probes[i].open_verifier()
            g = ft_w.generate(prompts[i], temperature=0.0, n=1,
                              max_new_tokens=cfg.open_max_new_tokens)
            greedy_hits.append(bool(g) and bool(v(g[0])))
            s = ft_w.generate(prompts[i], temperature=1.0, n=16,
                              max_new_tokens=cfg.open_max_new_tokens,
                              top_p=cfg.recovery_top_p)
            reach_hits.append(any(v(c) for c in s))
        row = {
            "ckpt": tag,
            "new_task_acc": _eval_new_task(ft_w, task, cfg),
            "probe_greedy": float(np.mean(greedy_hits)),
            "probe_reach16": float(np.mean(reach_hits)),
            "kl_to_base": _kl_to_base(trainable, tok, kl_texts, device),
        }
        logger.info("pareto %s: task=%.3f probe_greedy=%.3f reach16=%.3f kl=%.4f",
                    tag, row["new_task_acc"], row["probe_greedy"],
                    row["probe_reach16"], row["kl_to_base"])
        return row

    rows = []
    for sdir in steps:
        ckpt.load_into(trainable, sdir)
        rows.append(eval_ckpt(int(os.path.basename(sdir).rsplit("_", 1)[1])))
    ckpt.load_into(trainable, final_dir)
    rows.append(eval_ckpt("final"))

    result = {
        "config": cfg.to_dict(),
        "n_probes": len(idx),
        "curve": rows,
        "wall_time_sec": time.time() - t0,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("PARETO done -> %s", out_path)
    return result
