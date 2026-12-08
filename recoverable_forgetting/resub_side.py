"""Resubmission side studies (plan section 2).

instruct : What kind of forgetting does real instruction tuning cause?
           Screen all answerable SQuAD-v2 validation questions (closed book, "Q: .. A:")
           with a base model and its instruct version.  A = base-correct & instruct-wrong
           ("forgotten by instruction tuning"); B = base-wrong & instruct-wrong, matched to
           A's answer word length.  Observational (A was not randomly assigned).
           From the instruct model with a fresh LoRA: k=0 readout, then restudy
           WikiText / NQ (evaluate A and B), direct A, direct B, at k = 2..64.
layers   : Where does each kind of forgetting live?  From saved post-interference
           checkpoints, restudy {WikiText, A, B} with training restricted to
           {all, top-4, bottom-4} transformer blocks, k in {8, 32}.

Usage:
  python -m recoverable_forgetting.resub_side screen --pair llama
  python -m recoverable_forgetting.resub_side instruct --pair llama --seed 42
  python -m recoverable_forgetting.resub_side layers --cell dbp_lora --seed 42
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import checkpoint as ckpt
from .data.realknow import build_qa_task, load_realknow_pool
from .facts_memory import _eval_open, _train
from .pipeline import _seed_everything, build_models
from .rebuttal_exps import (DBPEDIA_LABELS, HEADLINE_CFG, _generative_cfg, _register_generative,
                            atomic_write, load_cfg, nq_items, readout, wikitext_task)

logger = logging.getLogger("recoverable_forgetting.resub_side")
OUT = Path("results/recoverable_forgetting/resub_side")
PAIRS = {"llama": ("meta-llama/Llama-3.2-3B", "meta-llama/Llama-3.2-3B-Instruct"),
         "qwen": ("Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct")}
POOL_SEED, POOL_N, SET_N = 0, 6000, 150
INSTRUCT_BUDGETS = [2, 4, 8, 16, 32, 64]


def _cfg_for(model_name: str, seed: int):
    # headline recipe (LoRA r64, lr 3e-4, raw "Q: .. A:" prompts, no chat template)
    return load_cfg(HEADLINE_CFG, seed=seed, model_name=model_name, use_chat_template=False,
                    output_dir=str(OUT / "instruct" / model_name.split("/")[-1].lower()))


# ------------------------------------------------------------ instruct study
def screen(pair: str) -> dict:
    out = OUT / "instruct" / f"screen_{pair}.json"
    if out.exists():
        return json.loads(out.read_text())
    pool = load_realknow_pool(POOL_SEED, POOL_N)
    task = build_qa_task("screen", pool)
    res = {"n_pool": len(pool), "ids": [str(it["id"]) for it in pool]}
    for role, name in zip(("base", "instruct"), PAIRS[pair]):
        cfg = _cfg_for(name, 0)
        _seed_everything(0)
        base, ft, tr, tok = build_models(cfg, separate_full_base=False)
        res[role] = _eval_open(base, task, cfg)["per_item"]
        logger.info("[screen %s] %s correct = %.3f", pair, role, float(np.mean(res[role])))
        del base, ft, tr
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()
    atomic_write(out, res)
    return res


def _answer_len(it):
    return min(len(str(it["answers"][0]).split()), 4)


def instruct(pair: str, seed: int, force=False) -> dict:
    out = OUT / "instruct" / f"{pair}_seed{seed}.json"
    if out.exists() and not force:
        return json.loads(out.read_text())
    t0 = time.time()
    sc = screen(pair)
    pool = {str(it["id"]): it for it in load_realknow_pool(POOL_SEED, POOL_N)}
    b, i = np.array(sc["base"]), np.array(sc["instruct"])
    ids = np.array(sc["ids"])
    forgotten = [pool[x] for x in ids[b & ~i]]
    never = [pool[x] for x in ids[~b & ~i]]
    descr = {"base_correct": int(b.sum()), "instruct_correct": int(i.sum()),
             "base_correct_instruct_wrong": int((b & ~i).sum()),
             "base_wrong_instruct_correct": int((~b & i).sum()), "n_pool": len(ids)}
    rng = random.Random(seed)
    A = rng.sample(forgotten, min(SET_N, len(forgotten)))
    by_len = defaultdict(list)
    for it in never:
        by_len[_answer_len(it)].append(it)
    for v in by_len.values():
        rng.shuffle(v)
    B = []
    for it in A:                                   # answer-length matched control
        L = _answer_len(it)
        if by_len[L]:
            B.append(by_len[L].pop())
    tA, tB = build_qa_task("instr_A", A), build_qa_task("instr_B", B)

    cfg = _cfg_for(PAIRS[pair][1], seed)
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg, separate_full_base=False)
    init_dir = str(OUT / "instruct" / "_init" / f"{pair}_seed{seed}")
    ckpt.save(tr, init_dir)                        # zero-init adapter == instruct model
    res = {"pair": pair, "seed": seed, "describe": descr, "nA": len(A), "nB": len(B),
           "A_ids": [str(x["id"]) for x in A], "B_ids": [str(x["id"]) for x in B],
           "k0": {"A": readout(ft, tA, cfg, labels=set()), "B": readout(ft, tB, cfg, labels=set())}}
    logger.info("[instruct %s %d] k0 A=%.3f B=%.3f lpA-lpB=%.2f", pair, seed, res["k0"]["A"]["greedy"],
                res["k0"]["B"]["greedy"], res["k0"]["A"]["gold_logprob_mean"] - res["k0"]["B"]["gold_logprob_mean"])
    arms = {"wikitext": wikitext_task(seed, len(A)),
            "nq_open": build_qa_task("instr_nq", nq_items(seed, len(A))),
            "direct_A": tA, "direct_B": tB}
    rows = []
    for arm, task in arms.items():
        for k in INSTRUCT_BUDGETS:
            assert ckpt.load_into(tr, init_dir)
            _train(tr, tok, task, cfg, k, seed + k)
            row = {"arm": arm, "k": k}
            if arm != "direct_B":
                row["A"] = _eval_open(ft, tA, cfg)["greedy"]
            if arm != "direct_A":
                row["B"] = _eval_open(ft, tB, cfg)["greedy"]
            rows.append(row)
            logger.info("[instruct %s %d] %-9s k=%-3d %s", pair, seed, arm, k,
                        {x: round(v, 3) for x, v in row.items() if x in ("A", "B")})
            atomic_write(out.with_suffix(".partial.json"), {**res, "restudy": rows})
    res.update(restudy=rows, wall_time_sec=time.time() - t0, config=cfg.to_dict())
    atomic_write(out, res)
    return res


# ------------------------------------------------------------ layer study
LAYER_CELLS = ("dbp_lora", "alp_lora", "dbp_full")


def _layer_cfg(cell: str, seed: int):
    if cell == "dbp_lora":
        return load_cfg(HEADLINE_CFG, seed=seed), DBPEDIA_LABELS
    if cell == "alp_lora":
        _register_generative()
        return _generative_cfg("alpaca", 800, seed, 1e-3, "alpaca_s800_lr0.001_acqfix_full"), set()
    from . import resub_map as m
    m._register_resub_tasks()
    return m.cell_cfg("llama3b_full_dbpedia", seed, m.chosen("llama3b_full_dbpedia")["cond"], "full"), DBPEDIA_LABELS


def _scope_params(model, scope: str, n_layers: int):
    keep = None
    if scope == "top4":
        keep = set(range(n_layers - 4, n_layers))
    elif scope == "bottom4":
        keep = set(range(4))
    sel = []
    for name, p in model.named_parameters():
        m = re.search(r"layers\.(\d+)\.", name)
        sel.append((p, keep is None or (m is not None and int(m.group(1)) in keep)))
    return sel


def layers(cell: str, seed: int, force=False) -> dict:
    out = OUT / "layers" / f"{cell}_seed{seed}.json"
    if out.exists() and not force:
        return json.loads(out.read_text())
    t0 = time.time()
    from .realknow_memory import build_realknow_split
    cfg, labels = _layer_cfg(cell, seed)
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg, separate_full_base=False)
    split = build_realknow_split(base, cfg, tok)
    tA, tB = build_qa_task("ly_A", split["acquired"]), build_qa_task("ly_B", split["novice"])
    post_b = ckpt.ckpt_dir(cfg, "realknow_interaction_postB")
    assert ckpt.load_into(tr, post_b), post_b
    kw = cfg.method_kwargs or {}
    rcfg = dataclasses.replace(cfg, lr=float(kw["cm_restudy_lr"])) if kw.get("cm_restudy_lr") else cfg
    n_layers = tr.config.num_hidden_layers if hasattr(tr, "config") else 28
    orig = {id(p): p.requires_grad for p in tr.parameters()}
    # frozen lower blocks + (reentrant) gradient checkpointing would cut the graph
    # before the trainable top blocks; make the embedding output require grad.
    if hasattr(tr, "enable_input_require_grads"):
        tr.enable_input_require_grads()
    res = {"cell": cell, "seed": seed, "n_layers": n_layers,
           "k0": {"A": _eval_open(ft, tA, cfg)["greedy"], "B": _eval_open(ft, tB, cfg)["greedy"]}}
    arms = {"wikitext": wikitext_task(seed, len(split["disjoint_known"])), "direct_A": tA, "direct_B": tB}
    rows = []
    for scope in ("all", "top4", "bottom4"):
        for arm, task in arms.items():
            for k in (8, 32):
                assert ckpt.load_into(tr, post_b)
                sel = _scope_params(tr, scope, n_layers)
                for p, on in sel:
                    p.requires_grad_(orig[id(p)] and on)
                n_train = sum(p.numel() for p, _ in sel if p.requires_grad)
                _train(tr, tok, task, rcfg, k, seed + k)
                for p, _ in sel:
                    p.requires_grad_(orig[id(p)])
                row = {"scope": scope, "arm": arm, "k": k, "n_trainable": int(n_train)}
                if arm != "direct_B":
                    row["A"] = _eval_open(ft, tA, cfg)["greedy"]
                if arm != "direct_A":
                    row["B"] = _eval_open(ft, tB, cfg)["greedy"]
                rows.append(row)
                logger.info("[layers %s %d] %-7s %-8s k=%-2d %s", cell, seed, scope, arm, k,
                            {x: round(v, 3) for x, v in row.items() if x in ("A", "B")})
                atomic_write(out.with_suffix(".partial.json"), {**res, "restudy": rows})
    res.update(restudy=rows, wall_time_sec=time.time() - t0)
    atomic_write(out, res)
    return res


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["screen", "instruct", "layers"])
    ap.add_argument("--pair", default="llama"); ap.add_argument("--cell", default="dbp_lora")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.mode == "screen":
        screen(a.pair)
    elif a.mode == "instruct":
        instruct(a.pair, a.seed, a.force)
    else:
        layers(a.cell, a.seed, a.force)


if __name__ == "__main__":
    main()
