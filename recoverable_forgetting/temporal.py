"""Temporal-sampling recovery operator (cf. Temporal Sampling, arXiv:2505.20196).

Does the support-eviction floor survive sampling across TRAINING checkpoints?
For the probes that remain sampling-evicted on the FINAL model (subset selection
and best-of-N protocol identical to the recovery suite), try best-of-N from each
intermediate adapter snapshot ``step_<k>``. Requires a cell trained with
``method_kwargs={'save_ckpt_every': k}`` and a result JSON carrying ``keep_idx``.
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
from .pipeline import _seed_everything, build_models, output_path
from .probe_eval import EvalEngine

logger = logging.getLogger("recoverable_forgetting.temporal")


def run_temporal(cfg: ExperimentConfig, force: bool = False) -> Dict:
    out_path = Path(cfg.output_dir) / "temporal" / f"{cfg.slug.replace('/', '__')}.json"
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
    base_w, ft_w, trainable, tok = build_models(cfg)
    from . import checkpoint as ckpt
    final_dir = ckpt.ckpt_dir(cfg)
    if not ckpt.has_checkpoint(final_dir):
        raise SystemExit(f"no final adapter at {final_dir}")
    steps = sorted(glob.glob(ckpt.ckpt_dir(cfg, "step_*")),
                   key=lambda p: int(p.rsplit("_", 1)[1]))
    if not steps:
        raise SystemExit("no step_<k> snapshots — train with "
                         "method_kwargs={'save_ckpt_every': k}")

    engine = EvalEngine(cfg)
    prompts = {i: engine._fmt(ft_w, probes[i]) for i in keep_idx}
    # subset selection identical to EvalEngine._recovery_suite
    idx = [i for i in keep_idx if probes[i].open_verifier() is not None]
    rng = np.random.default_rng(cfg.seed)
    if len(idx) > cfg.recovery_max_probes:
        idx = sorted(rng.choice(idx, cfg.recovery_max_probes, replace=False).tolist())

    K = cfg.recovery_n_samples

    def best_of(i: int):
        """(best per-temp rate, samples drawn until first hit or None, total
        samples drawn); early-exits on the first hitting temperature (only the
        any-hit vs evicted status is consumed, so semantics are unchanged)."""
        v = probes[i].open_verifier()
        best, hit, drawn = 0.0, None, 0
        for T in cfg.recovery_temps:
            comps = ft_w.generate(prompts[i], temperature=T, n=K,
                                  max_new_tokens=cfg.open_max_new_tokens,
                                  top_p=cfg.recovery_top_p)
            ok = [bool(v(c)) for c in comps]
            r = float(np.mean(ok)) if comps else 0.0
            if hit is None and any(ok):
                hit = drawn + ok.index(True) + 1
            drawn += len(comps)
            best = max(best, r)
            if best > 0.0:
                break
        return best, hit, drawn

    ckpt.load_into(trainable, final_dir)
    evicted = [i for i in idx if best_of(i)[0] <= 0.0]
    logger.info("final model: %d/%d sampling-evicted", len(evicted), len(idx))

    remaining = list(evicted)
    per_ckpt: Dict[str, int] = {}
    # inference cost of the temporal operator: samples drawn (across all
    # checkpoints scanned, latest first) until an evicted item resurfaces
    spent = {i: 0 for i in evicted}
    cost_samples: Dict[int, int] = {}
    for sdir in reversed(steps):            # latest snapshot first
        name = os.path.basename(sdir)
        if not remaining:
            per_ckpt[name] = 0
            continue
        ckpt.load_into(trainable, sdir)
        rec = set()
        for i in remaining:
            best, hit, drawn = best_of(i)
            if best > 0.0:
                cost_samples[i] = spent[i] + hit
                rec.add(i)
            else:
                spent[i] += drawn
        remaining = [i for i in remaining if i not in rec]
        per_ckpt[name] = len(rec)
        logger.info("%s recovers %d (%d remain)", name, len(rec), len(remaining))

    result = {
        "config": cfg.to_dict(),
        "n_probes": len(idx),
        "n_ckpts": len(steps),
        "ckpt_steps": [int(s.rsplit("_", 1)[1]) for s in steps],
        "evicted_sampling_final": len(evicted) / max(len(idx), 1),
        "temporal_recovers_of_evicted":
            (len(evicted) - len(remaining)) / max(len(evicted), 1),
        "evicted_after_temporal": len(remaining) / max(len(idx), 1),
        "recovered_per_ckpt": per_ckpt,
        # cost to retrieve via time: samples the operator drew before each
        # evicted item resurfaced (token cost <= samples * open_max_new_tokens)
        "temporal_cost_samples": sorted(cost_samples.values()),
        "temporal_cost_samples_median":
            float(np.median(list(cost_samples.values()))) if cost_samples else None,
        "temporal_cost_samples_mean":
            float(np.mean(list(cost_samples.values()))) if cost_samples else None,
        "budget_samples_per_ckpt": K * len(cfg.recovery_temps),
        "max_new_tokens": cfg.open_max_new_tokens,
        "wall_time_sec": time.time() - t0,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("TEMPORAL done -> %s", out_path)
    return result
