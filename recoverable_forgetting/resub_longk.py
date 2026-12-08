"""Why does disjoint restudy first restore A, then lose it (Fig. 3a, 3c)?

Hypotheses (pre-registered in research-evaluations/resubmission-plan-2026-11-27.md):
  H-overwrite : at large budgets, restudying C becomes new interference for A.
                Prediction: C's own access keeps rising (or holds) from k=32 to 256
                while A falls; restudying A itself keeps A high (SQuAD).
  H-wording   : with fictional facts, long restudy overfits the restudy wording.
                Prediction: after restudying A, A under the restudy wording stays
                high at k=256 while A under the held-out wording falls.

From the saved post-interference checkpoints (no new acquisition/interference):
  squad : LoRA DBpedia factorial (seeds 42-49 \ 45). Arms: restudy C (eval A, B, C),
          restudy A (eval A, C). k in {8,16,32,64,128,256}.
  wording: fictional-fact study (seeds 1-5, 42, 43). Arms: restudy C, restudy A.
          A and C evaluated under the held-out, restudy and acquisition wordings.

Usage: python -m recoverable_forgetting.resub_longk {squad|wording} --seed S
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from pathlib import Path

from . import checkpoint as ckpt
from .data.realknow import build_qa_task
from .data.synthfacts import build_entity_splits, build_semantic_fact_task
from .facts_memory import _eval_open, _train
from .pipeline import _seed_everything, build_models
from .rebuttal_exps import HEADLINE_CFG, atomic_write, load_cfg

logger = logging.getLogger("recoverable_forgetting.resub_longk")
OUT = Path("results/recoverable_forgetting/resub_longk")
KS = [8, 16, 32, 64, 128, 256]


def squad(seed: int, force=False):
    out = OUT / f"squad_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    from .realknow_memory import build_realknow_split
    cfg = load_cfg(HEADLINE_CFG, seed=seed)
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg, separate_full_base=False)
    sp = build_realknow_split(base, cfg, tok)
    T = {"A": build_qa_task("lk_A", sp["acquired"]), "B": build_qa_task("lk_B", sp["novice"]),
         "C": build_qa_task("lk_C", sp["disjoint_known"])}
    post_b = ckpt.ckpt_dir(cfg, "realknow_interaction_postB")
    assert ckpt.load_into(tr, post_b), post_b
    kw = cfg.method_kwargs or {}
    rcfg = dataclasses.replace(cfg, lr=float(kw["cm_restudy_lr"])) if kw.get("cm_restudy_lr") else cfg
    res = {"study": "squad", "seed": seed, "k0": {x: _eval_open(ft, T[x], cfg)["greedy"] for x in "ABC"}}
    rows = []
    for arm, evals in (("restudy_C", "ABC"), ("restudy_A", "AC")):
        for k in KS:
            assert ckpt.load_into(tr, post_b)
            tm = _train(tr, tok, T[arm[-1]], rcfg, k, seed + k)
            row = {"arm": arm, "k": k, "final_loss": tm.get("final_loss")}
            for x in evals:
                row[x] = _eval_open(ft, T[x], cfg)["greedy"]
            rows.append(row)
            logger.info("[squad %d] %s k=%d %s", seed, arm, k, {x: round(row[x], 3) for x in evals})
            atomic_write(out.with_suffix(".partial.json"), {**res, "rows": rows})
    res.update(rows=rows, wall_time_sec=time.time() - t0)
    atomic_write(out, res)


def wording(seed: int, force=False):
    out = OUT / f"wording_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    cfg = load_cfg("configs/semantic_holdout_llama3b.yaml", seed=seed)
    kw = cfg.method_kwargs or {}
    sp = build_entity_splits(cfg.seed, n_per_split=int(kw.get("sh_entities_per_set", 30)))
    items = {"A": sp["acquired"], "B": sp["novice"], "C": sp["interference"]}
    views = ("evaluation", "restoration", "acquisition")      # held-out, restudy, original wording
    E = {(x, v): build_semantic_fact_task(f"lk_{x}_{v}", items[x], "restoration", eval_view=v)
         for x in "ABC" for v in views}
    R = {x: build_semantic_fact_task(f"lk_restudy_{x}", items[x], "restoration") for x in "AC"}
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg, separate_full_base=False)
    post_b = ckpt.ckpt_dir(cfg, "semantic_holdout_postB")
    assert ckpt.load_into(tr, post_b), post_b
    rcfg = dataclasses.replace(cfg, lr=float(kw["sh_restudy_lr"])) if kw.get("sh_restudy_lr") else cfg
    ev = lambda x, v: _eval_open(ft, E[(x, v)], cfg)["greedy"]
    res = {"study": "wording", "seed": seed, "k0": {f"{x}_{v}": ev(x, v) for x in "ABC" for v in views}}
    rows = []
    for arm in ("restudy_C", "restudy_A"):
        for k in KS:
            assert ckpt.load_into(tr, post_b)
            tm = _train(tr, tok, R[arm[-1]], rcfg, k, seed + k)
            row = {"arm": arm, "k": k, "final_loss": tm.get("final_loss")}
            for x in ("A", "C") + (("B",) if arm == "restudy_C" else ()):
                for v in views:
                    row[f"{x}_{v}"] = ev(x, v)
            rows.append(row)
            logger.info("[wording %d] %s k=%d A(eval/restudy/acq)=%.2f/%.2f/%.2f C(eval/restudy)=%.2f/%.2f",
                        seed, arm, k, row["A_evaluation"], row["A_restoration"], row["A_acquisition"],
                        row["C_evaluation"], row["C_restoration"])
            atomic_write(out.with_suffix(".partial.json"), {**res, "rows": rows})
    res.update(rows=rows, wall_time_sec=time.time() - t0)
    atomic_write(out, res)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["squad", "wording"])
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    (squad if a.study == "squad" else wording)(a.seed, a.force)


if __name__ == "__main__":
    main()
