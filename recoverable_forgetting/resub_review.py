"""Experiments requested by the internal review of the ICML draft (2026-12-05).

Pre-registered predictions: research-evaluations/resubmission-plan-2026-11-27.md,
section "Review experiments (2026-12-05)".

freshlora  : the full-FT post-interference checkpoints (DBpedia, Alpaca) restudied through a
             FRESH LoRA adapter with the LoRA recipe (lr 3e-4), i.e. the same restudy that
             gives format loss on LoRA checkpoints. Arms: WikiText, C, NQ -> eval A,B;
             direct A; direct B. k in 2..64.
fullrestudy: full-FT DBpedia checkpoint, full-parameter restudy at higher LRs (1e-4, 2e-4).
mechanism  : LoRA DBpedia anchor. Does WikiText restudy move the adapter back toward the base
             model (shrink the LoRA update)? Logs ||dW|| and the alignment of the restudy
             update with -dW for WikiText, C and direct-A restudy, plus two controls:
             a random parameter update with the same norm as the WikiText update, and a pure
             shrink of the adapter that removes the same amount of ||dW||.
instructctl: base-vs-instruct controls. (i) k=0 readout of A and B with the instruct model's
             chat template, (ii) a wrong-output restorer (NQ questions answered "unknown"),
             (iii) a random update norm-matched to the WikiText k=8 update.

Usage: python -m recoverable_forgetting.resub_review MODE --seed S [--cell C] [--pair P]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from pathlib import Path

import numpy as np

from . import checkpoint as ckpt
from .data.realknow import build_qa_task
from .facts_memory import _eval_open, _train
from .pipeline import _seed_everything, build_models
from .rebuttal_exps import (HEADLINE_CFG, _generative_cfg, _register_generative, atomic_write,
                            load_cfg, nq_items, wikitext_task)

logger = logging.getLogger("recoverable_forgetting.resub_review")
OUT = Path("results/recoverable_forgetting/resub_review")
KS = [2, 4, 8, 16, 32, 64]


# ------------------------------------------------------------------ helpers
def _full_cell_cfg(cell: str, seed: int):
    from . import resub_map as m
    m._register_resub_tasks()
    return m.cell_cfg(cell, seed, m.chosen(cell)["cond"], "full")


def _sets(cfg, base, tok):
    from .realknow_memory import build_realknow_split, split_path
    assert split_path(cfg).exists(), split_path(cfg)
    sp = build_realknow_split(base, cfg, tok)
    return {"A": build_qa_task("rv_A", sp["acquired"]), "B": build_qa_task("rv_B", sp["novice"]),
            "C": build_qa_task("rv_C", sp["disjoint_known"]), "nC": len(sp["disjoint_known"])}


def _load_full_into_peft(tr, path: str):
    """Load a full-FT state dict into the base weights of a PEFT-wrapped model."""
    import torch
    sd = torch.load(str(Path(path) / "full_state.pt"), map_location="cpu")
    target = tr.get_base_model()
    tkeys = set(target.state_dict().keys())
    remap, missing = {}, []
    for k, v in sd.items():
        if k in tkeys:
            remap[k] = v
        else:
            alt = k.replace(".weight", ".base_layer.weight").replace(".bias", ".base_layer.bias")
            if alt in tkeys:
                remap[alt] = v
            else:
                missing.append(k)
    assert not missing, f"{len(missing)} unmapped keys, e.g. {missing[:3]}"
    res = target.load_state_dict(remap, strict=False)
    bad = [k for k in res.missing_keys if "lora_" not in k]
    assert not bad, f"base weights not loaded: {bad[:3]}"


def _arms(T, seed):
    return {"wikitext": wikitext_task(seed, T["nC"]), "C_true": T["C"],
            "nq_open": build_qa_task("rv_nq", nq_items(seed, T["nC"])),
            "direct_A": T["A"], "direct_B": T["B"]}


def _sweep(ft, tr, tok, T, rcfg, cfg, reset, seed, out, res, ks=KS):
    rows = []
    for arm, task in _arms(T, seed).items():
        for k in ks:
            reset()
            _train(tr, tok, task, rcfg, k, seed + k)
            row = {"arm": arm, "k": k}
            if arm != "direct_B":
                row["A"] = _eval_open(ft, T["A"], cfg)["greedy"]
            if arm != "direct_A":
                row["B"] = _eval_open(ft, T["B"], cfg)["greedy"]
            rows.append(row)
            logger.info("[%s %d] %-9s k=%-3d %s", res["mode"], seed, arm, k,
                        {x: round(v, 3) for x, v in row.items() if x in ("A", "B")})
            atomic_write(out.with_suffix(".partial.json"), {**res, "rows": rows})
    return rows


# ------------------------------------------------------------------ modes
def freshlora(cell: str, seed: int, force=False):
    out = OUT / "freshlora" / f"{cell}_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    fcfg = _full_cell_cfg(cell, seed)
    # LoRA model with the LoRA restudy recipe, same split and checkpoint as the full-FT cell
    cfg = dataclasses.replace(fcfg, finetune_mode="lora", gradient_checkpointing=False, lr=3e-4)
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg, separate_full_base=False)
    T = _sets(fcfg, base, tok)
    _load_full_into_peft(tr, ckpt.ckpt_dir(fcfg, "realknow_interaction_postB"))
    init = str(OUT / "freshlora" / "_init" / f"{cell}_seed{seed}")
    ckpt.save(tr, init)                      # zero-init adapter on top of the full-FT weights
    reset = lambda: ckpt.load_into(tr, init)
    res = {"mode": f"freshlora:{cell}", "seed": seed, "restudy": "fresh LoRA r64, lr 3e-4",
           "k0": {x: _eval_open(ft, T[x], cfg)["greedy"] for x in "AB"}}
    res["rows"] = _sweep(ft, tr, tok, T, cfg, cfg, reset, seed, out, res)
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


def fullrestudy(seed: int, lr: float, force=False):
    out = OUT / "fullrestudy" / f"fdbp_lr{lr:g}_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    cfg = _full_cell_cfg("llama3b_full_dbpedia", seed)
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg, separate_full_base=False)
    T = _sets(cfg, base, tok)
    post_b = ckpt.ckpt_dir(cfg, "realknow_interaction_postB")
    reset = lambda: ckpt.load_into(tr, post_b)
    assert reset()
    rcfg = dataclasses.replace(cfg, lr=lr)
    res = {"mode": f"fullrestudy:lr{lr:g}", "seed": seed, "restudy_lr": lr,
           "k0": {x: _eval_open(ft, T[x], cfg)["greedy"] for x in "AB"}}
    res["rows"] = _sweep(ft, tr, tok, T, rcfg, cfg, reset, seed, out, res, ks=[2, 4, 8, 16, 32])
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


def _lora_modules(tr):
    return [m for _, m in tr.named_modules() if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {})]


def _dW(mod):
    return mod.scaling["default"] * (mod.lora_B["default"].weight.float() @ mod.lora_A["default"].weight.float())


def _lora_ref(tr):
    """Reference dW per module, on CPU (the full concatenation does not fit a 40GB GPU)."""
    import torch
    with torch.no_grad():
        return [_dW(m).cpu() for m in _lora_modules(tr)]


def _lora_stats(tr, ref):
    """||dW||, ||dW_ref||, and cos(dW - dW_ref, -dW_ref), accumulated module by module."""
    import torch
    n1 = n0 = nu = dot = 0.0
    with torch.no_grad():
        for m, r in zip(_lora_modules(tr), ref):
            d1 = _dW(m); r = r.to(d1.device); u = d1 - r
            n1 += float((d1 * d1).sum()); n0 += float((r * r).sum()); nu += float((u * u).sum())
            dot += float((u * -r).sum())
            del d1, r, u
    n1, n0, nu = n1 ** 0.5, n0 ** 0.5, nu ** 0.5
    return {"dW_norm": n1, "ref_norm": n0, "rel_change": nu / n0,
            "cos_update_vs_minus_dW": dot / max(nu * n0, 1e-12), "shrink_fraction": 1 - n1 / n0}


def mechanism(seed: int, force=False):
    import torch
    out = OUT / "mechanism" / f"dbp_lora_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    cfg = load_cfg(HEADLINE_CFG, seed=seed)
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg, separate_full_base=False)
    T = _sets(cfg, base, tok)
    post_b = ckpt.ckpt_dir(cfg, "realknow_interaction_postB")
    assert ckpt.load_into(tr, post_b)
    rcfg = dataclasses.replace(cfg, lr=float(cfg.method_kwargs["cm_restudy_lr"])) \
        if (cfg.method_kwargs or {}).get("cm_restudy_lr") else cfg
    ref = _lora_ref(tr)
    params = [p for p in tr.parameters() if p.requires_grad]
    p0 = [p.detach().clone() for p in params]
    ev = lambda: {x: _eval_open(ft, T[x], cfg)["greedy"] for x in "AB"}
    res = {"mode": "mechanism", "seed": seed, "dW_norm_postB": _lora_stats(tr, ref)["ref_norm"], "k0": ev(), "rows": []}
    arms = {"wikitext": wikitext_task(seed, T["nC"]), "C_true": T["C"], "direct_A": T["A"]}
    wiki_param_delta = {}
    for arm, task in arms.items():
        for k in (8, 32):
            assert ckpt.load_into(tr, post_b)
            _train(tr, tok, task, rcfg, k, seed + k)
            row = {"arm": arm, "k": k, **ev(), **_lora_stats(tr, ref)}
            if arm == "wikitext":
                wiki_param_delta[k] = [(p.detach() - q).cpu() for p, q in zip(params, p0)]
            res["rows"].append(row)
            logger.info("[mech %d] %s k=%d %s", seed, arm, k, {x: round(v, 3) for x, v in row.items() if x not in ("arm", "k")})
    # controls matched to the WikiText k=8 update
    g = torch.Generator(device="cpu").manual_seed(seed)
    for k in (8, 32):
        delta = wiki_param_delta[k]
        # (a) random parameter update with the same per-tensor norm
        assert ckpt.load_into(tr, post_b)
        with torch.no_grad():
            for p, dlt in zip(params, delta):
                r = torch.randn(p.shape, generator=g).to(p.device, p.dtype)
                p.add_(r * (dlt.float().norm() / r.float().norm().clamp_min(1e-12)).to(p.dtype))
        res["rows"].append({"arm": "random_norm_matched", "k": k, **ev(), **_lora_stats(tr, ref)})
        # (b) pure shrink of the LoRA update removing the same amount of ||dW|| as WikiText
        wiki = [r for r in res["rows"] if r["arm"] == "wikitext" and r["k"] == k][0]
        s = max(wiki["dW_norm"] / res["dW_norm_postB"], 0.0)
        assert ckpt.load_into(tr, post_b)
        with torch.no_grad():
            for name, mod in tr.named_modules():
                if hasattr(mod, "lora_B") and "default" in getattr(mod, "lora_B", {}):
                    mod.lora_B["default"].weight.mul_(s)
        res["rows"].append({"arm": "shrink_norm_matched", "k": k, "scale": s, **ev()})
        logger.info("[mech %d] controls k=%d %s", seed, k, res["rows"][-2:])
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


def instructctl(pair: str, seed: int, force=False):
    import torch
    from .resub_side import PAIRS, _cfg_for
    out = OUT / "instructctl" / f"{pair}_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    prev = json.loads(Path(f"results/recoverable_forgetting/resub_side/instruct/{pair}_seed{seed}.json").read_text())
    from .data.realknow import load_realknow_pool
    from .resub_side import POOL_N, POOL_SEED
    pool = {str(it["id"]): it for it in load_realknow_pool(POOL_SEED, POOL_N)}
    A = [pool[i] for i in prev["A_ids"]]; B = [pool[i] for i in prev["B_ids"]]
    tA, tB = build_qa_task("ic_A", A), build_qa_task("ic_B", B)
    cfg = _cfg_for(PAIRS[pair][1], seed)
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg, separate_full_base=False)
    init = str(OUT / "instructctl" / "_init" / f"{pair}_seed{seed}")
    ckpt.save(tr, init)
    # (i) chat-template readout: is the fact answerable when the instruct model is used as intended?
    def chat_access(items):
        hits = []
        for it in items:
            msgs = [{"role": "user", "content": f"Answer with a short phrase only. {it['question'].strip()}"}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(next(tr.parameters()).device)
            with torch.no_grad():
                gen = tr.generate(**ids, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
            txt = tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
            hits.append(_match(it, txt))
        return float(np.mean(hits))
    res = {"mode": f"instructctl:{pair}", "seed": seed,
           "k0_raw": {"A": _eval_open(ft, tA, cfg)["greedy"], "B": _eval_open(ft, tB, cfg)["greedy"]},
           "k0_chat": {"A": chat_access(A), "B": chat_access(B)}, "rows": []}
    logger.info("[instructctl %s %d] raw %s chat %s", pair, seed, res["k0_raw"], res["k0_chat"])
    params = [p for p in tr.parameters() if p.requires_grad]
    nq = nq_items(seed, len(A))
    const = build_qa_task("ic_const", [{"id": f"{x['id']}__u", "question": x["question"], "answers": ["unknown"]} for x in nq])
    g = torch.Generator(device="cpu").manual_seed(seed)
    for k in (8, 32):
        # wikitext (reference) and its parameter update
        assert ckpt.load_into(tr, init)
        p0 = [p.detach().clone() for p in params]
        _train(tr, tok, wikitext_task(seed, len(A)), cfg, k, seed + k)
        delta = [p.detach() - q for p, q in zip(params, p0)]
        res["rows"].append({"arm": "wikitext", "k": k, "A": _eval_open(ft, tA, cfg)["greedy"], "B": _eval_open(ft, tB, cfg)["greedy"]})
        # wrong-output restorer
        assert ckpt.load_into(tr, init)
        _train(tr, tok, const, cfg, k, seed + k)
        res["rows"].append({"arm": "const_unknown", "k": k, "A": _eval_open(ft, tA, cfg)["greedy"], "B": _eval_open(ft, tB, cfg)["greedy"]})
        # random update with the same per-tensor norm as the WikiText update
        assert ckpt.load_into(tr, init)
        with torch.no_grad():
            for p, dlt in zip(params, delta):
                r = torch.randn(p.shape, generator=g).to(p.device, p.dtype)
                p.add_(r * (dlt.float().norm() / r.float().norm().clamp_min(1e-12)).to(p.dtype))
        res["rows"].append({"arm": "random_norm_matched", "k": k, "A": _eval_open(ft, tA, cfg)["greedy"], "B": _eval_open(ft, tB, cfg)["greedy"]})
        logger.info("[instructctl %s %d] k=%d %s", pair, seed, k, res["rows"][-3:])
        atomic_write(out.with_suffix(".partial.json"), res)
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


def crossed(acq: str, interf: str, seed: int, force=False):
    """2x2: acquisition {lora, full} x DBpedia interference {lora, full}; identical restudy.

    Each LoRA phase is merged into the weights when it ends, so after interference every cell
    is a plain model; all four are then restudied through the SAME fresh LoRA adapter
    (r64, lr 3e-4). Acquisition is 600 steps and interference 400 steps in every cell
    (batch 4, accumulation 2). Learning rates are the mode's recipe: LoRA 3e-4 for both phases;
    full FT 5e-5 (acquisition) and 1e-4 (interference, the gate-selected value).
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .data.tasks import load_task
    from .decode import ModelWrapper
    from .pipeline import _eval_new_task
    out = OUT / "crossed" / f"acq{acq}_int{interf}_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    cfg = load_cfg(HEADLINE_CFG, seed=seed)
    _seed_everything(seed)
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, torch_dtype=torch.bfloat16,
                                                 attn_implementation=cfg.attn_impl).to("cuda")
    lcfg = lambda: LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                              target_modules=cfg.lora_target_modules, task_type="CAUSAL_LM")
    wrap = lambda mdl: ModelWrapper(cfg.model_name, model=mdl, tokenizer=tok, device="cuda")

    def phase(mdl, mode, task, steps, lr):
        if mode == "lora":
            pm = get_peft_model(mdl, lcfg())
            _train(pm, tok, task, dataclasses.replace(cfg, lr=lr, gradient_checkpointing=False), steps, seed)
            return pm.merge_and_unload()
        for prm in mdl.parameters():          # a merged LoRA model comes back fully frozen
            prm.requires_grad_(True)
        mdl.gradient_checkpointing_enable()
        _train(mdl, tok, task, dataclasses.replace(cfg, lr=lr, gradient_checkpointing=True,
                                                   finetune_mode="full"), steps, seed)
        mdl.gradient_checkpointing_disable()
        return mdl

    ft = wrap(model); ft.gen_batch_size = cfg.gen_batch_size
    T = _sets(cfg, ft, tok)
    from .realknow_memory import build_realknow_split
    sp = build_realknow_split(ft, cfg, tok)
    phase_a = build_qa_task("cx_phaseA", sp["acquired"] + sp["disjoint_known"])
    model = phase(model, acq, phase_a, 600, 3e-4 if acq == "lora" else 5e-5)
    ft = wrap(model); ft.gen_batch_size = cfg.gen_batch_size
    res = {"mode": f"crossed:acq={acq},int={interf}", "seed": seed,
           "post_A": {x: _eval_open(ft, T[x], cfg)["greedy"] for x in "ABC"}}
    interference = load_task("dbpedia", n=cfg.n_train_examples, seed=seed)
    model = phase(model, interf, interference, 400, 3e-4 if interf == "lora" else 1e-4)
    ft = wrap(model); ft.gen_batch_size = cfg.gen_batch_size
    res["post_B"] = {x: _eval_open(ft, T[x], cfg)["greedy"] for x in "ABC"}
    res["dbpedia_acc"] = _eval_new_task(ft, interference, cfg)
    logger.info("[crossed %s/%s %d] post-A %s post-B %s dbpedia %.3f", acq, interf, seed,
                res["post_A"], res["post_B"], res["dbpedia_acc"])
    # identical restudy for every cell: fresh LoRA on the merged post-interference weights
    pm = get_peft_model(model, lcfg())
    ft = wrap(pm); ft.gen_batch_size = cfg.gen_batch_size
    init = str(OUT / "crossed" / "_init" / f"acq{acq}_int{interf}_seed{seed}")
    ckpt.save(pm, init)
    rcfg = dataclasses.replace(cfg, lr=3e-4, gradient_checkpointing=False)
    res["k0_lp"] = {}
    from .codebook_memory import _mean_logliks
    for x in "AB":
        res["k0_lp"][x] = float(np.mean(_mean_logliks(ft, [(p, " " + g) for p, g in T[x].eval_examples], cfg.seq_len, batch_size=8)))
    res["rows"] = _sweep(ft, pm, tok, T, rcfg, cfg, lambda: ckpt.load_into(pm, init), seed, out, res,
                         ks=[2, 4, 8, 16, 32])
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


def _match(item, text):
    from .data.realknow import answer_verifier
    return bool(answer_verifier(list(item["answers"]))(text))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["freshlora", "fullrestudy", "mechanism", "instructctl", "crossed"])
    ap.add_argument("--acq", default="lora"); ap.add_argument("--interf", default="lora")
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--cell", default="llama3b_full_dbpedia")
    ap.add_argument("--pair", default="qwen"); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.mode == "freshlora":
        freshlora(a.cell, a.seed, a.force)
    elif a.mode == "fullrestudy":
        fullrestudy(a.seed, a.lr, a.force)
    elif a.mode == "mechanism":
        mechanism(a.seed, a.force)
    elif a.mode == "instructctl":
        instructctl(a.pair, a.seed, a.force)
    else:
        crossed(a.acq, a.interf, a.seed, a.force)


if __name__ == "__main__":
    main()
