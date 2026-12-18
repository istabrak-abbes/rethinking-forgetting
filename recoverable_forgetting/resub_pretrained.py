"""Dose sweep on PRETRAINED facts (second panel, R2-W5, 2026-12-17).

A = SQuAD-v2 questions the base model answers in closed book; B = questions it does not answer,
matched to A one-to-one on answer length and on the base log-prob of the answer string under a
neutral prefix. Nothing is taught: A was learned in pre-training, so the comparison is observational.
Interference (fresh LoRA, same recipes as the randomized sweeps), then WikiText / NQ / direct restudy
from the shared post-interference checkpoint.

Usage: python -m recoverable_forgetting.resub_pretrained --task dbpedia --steps 400 --seed 42
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import checkpoint as ckpt
from .data.tasks import load_task
from .data.realknow import build_qa_task, load_realknow_pool
from .facts_memory import _eval_open, _train
from .pipeline import _eval_new_task, _seed_everything, build_models
from .realknow_memory import _base_answer_logprob
from .rebuttal_exps import (DBPEDIA_LABELS, HEADLINE_CFG, _register_generative, atomic_write,
                            load_cfg, nq_items, readout, wikitext_task)
from .resub_side import POOL_N, POOL_SEED, SET_N, _answer_len

logger = logging.getLogger("recoverable_forgetting.resub_pretrained")
OUT = Path("results/recoverable_forgetting/resub_pretrained")
SCREEN = Path("results/recoverable_forgetting/resub_side/instruct/screen_llama.json")
LR = {"dbpedia": 3e-4, "alpaca": 1e-3}          # interference LR of the randomized LoRA sweeps
KS = [2, 4, 8, 16, 32]


def split(base, cfg, seed: int):
    """Per-seed A and matched B; identical across tasks and doses for a seed."""
    out = OUT / "splits" / f"seed{seed}.json"
    pool = {str(it["id"]): it for it in load_realknow_pool(POOL_SEED, POOL_N)}
    if out.exists():
        d = json.loads(out.read_text())
        return [pool[i] for i in d["A"]], [pool[i] for i in d["B"]], d
    sc = json.loads(SCREEN.read_text()); ok = np.array(sc["base"], bool); ids = np.array(sc["ids"])
    rng = random.Random(seed)
    A = rng.sample([pool[i] for i in ids[ok]], SET_N)
    never = [pool[i] for i in ids[~ok]]
    sA, sN = _base_answer_logprob(base, A, cfg), _base_answer_logprob(base, never, cfg)
    free = defaultdict(list)
    for it, s in zip(never, sN):
        free[_answer_len(it)].append((s, it))
    B, sB = [], []
    for it, s in zip(A, sA):                       # same length, nearest answer-string likelihood
        c = free[_answer_len(it)]
        j = min(range(len(c)), key=lambda q: abs(c[q][0] - s))
        sb, b = c.pop(j); B.append(b); sB.append(sb)
    d = {"A": [str(x["id"]) for x in A], "B": [str(x["id"]) for x in B],
         "neutral_lp_A": float(np.mean(sA)), "neutral_lp_B": float(np.mean(sB))}
    out.parent.mkdir(parents=True, exist_ok=True); atomic_write(out, d)
    return A, B, d


def run(task: str, steps: int, seed: int, force=False):
    out = OUT / f"{task}_s{steps}" / f"seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    _register_generative()
    cfg = load_cfg(HEADLINE_CFG, seed=seed, task=task, n_train_steps=steps, lr=LR[task],
                   output_dir=str(OUT / f"{task}_s{steps}"))
    rcfg = dataclasses.replace(cfg, lr=3e-4)
    labels = DBPEDIA_LABELS if task == "dbpedia" else set()
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg)
    A, B, d = split(base, cfg, seed)
    tA, tB = build_qa_task("pt_A", A), build_qa_task("pt_B", B)
    pre = {"A": readout(ft, tA, cfg, False, labels), "B": readout(ft, tB, cfg, False, labels)}
    itask = load_task(task, n=cfg.n_train_examples, seed=seed)
    tm = _train(tr, tok, itask, cfg, steps, seed, method="sft", method_kwargs={})
    util = _eval_new_task(ft, itask, cfg)
    init = str(OUT / "_ckpt" / f"{task}_s{steps}_seed{seed}")
    ckpt.save(tr, init)
    res = {"task": task, "steps": steps, "seed": seed, "split": d, "util": util,
           "interf_loss": tm.get("final_loss"), "pre": pre,
           "k0": {"A": readout(ft, tA, cfg, True, labels), "B": readout(ft, tB, cfg, True, labels)}, "restudy": []}
    logger.info("[pt %s %d %d] pre A=%.3f B=%.3f | k0 A=%.3f B=%.3f lpgap=%.2f util=%.2f", task, steps, seed,
                pre["A"]["greedy"], pre["B"]["greedy"], res["k0"]["A"]["greedy"], res["k0"]["B"]["greedy"],
                res["k0"]["A"]["gold_logprob_mean"] - res["k0"]["B"]["gold_logprob_mean"], util)
    nq = build_qa_task("pt_nq", nq_items(seed, SET_N))
    arms = {"wikitext": (wikitext_task(seed, SET_N), KS), "direct": (None, KS), "nq_open": (nq, [8, 32])}
    for arm, (rt, ks) in arms.items():
        for k in ks:
            got = {}
            for x, own in (("A", tA), ("B", tB)):
                if arm == "direct" or x == "A":    # direct: one run per set; otherwise one shared run
                    assert ckpt.load_into(tr, init)
                    _train(tr, tok, own if arm == "direct" else rt, rcfg, k, seed + k)
                got[x] = _eval_open(ft, own, cfg)["greedy"]
            res["restudy"].append({"arm": arm, "k": k, **got, "gap": got["A"] - got["B"]})
            logger.info("[pt %s %d %d] %-8s k=%-2d A=%.3f B=%.3f", task, steps, seed, arm, k, got["A"], got["B"])
            atomic_write(out.with_suffix(".partial.json"), res)
    # can the model still learn at all? (lost-plasticity check, as for the 3200-step dose)
    assert ckpt.load_into(tr, init)
    _train(tr, tok, tA, rcfg, 256, seed + 256)
    res["late_A256"] = _eval_open(ft, tA, cfg)["greedy"]
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(LR)); ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run(a.task, a.steps, a.seed, a.force)
