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


# ------------------------------------------------------------------ repair rank
RR_RANKS = [1, 2, 4, 8, 16]


def _rr_setup(cell: str, seed: int):
    """Model at the post-interference state with a LoRA adapter ready for restudy.

    Returns (cfg_for_eval, restudy_cfg, base, ft, tr, tok, T, reset, k)."""
    if cell == "dbp_lora":
        cfg = load_cfg(HEADLINE_CFG, seed=seed); k = 8
    elif cell == "agn_lora":
        cfg = _full_cell_cfg("llama3b_lora_agnews", seed); k = 8
    elif cell in ("alp_lora", "alp_lora8"):     # alp_lora8: same checkpoint, k matched to WikiText (8)
        _register_generative()
        cfg = _generative_cfg("alpaca", 800, seed, 1e-3, "alpaca_s800_lr0.001_acqfix_full")
        k = 32 if cell == "alp_lora" else 8
    elif cell == "fdbp_full":
        fcfg = _full_cell_cfg("llama3b_full_dbpedia", seed)
        cfg = dataclasses.replace(fcfg, finetune_mode="lora", gradient_checkpointing=False, lr=3e-4); k = 32
    elif cell.startswith("dose_alp_"):            # LoRA dose cell: continue its own adapter, k=8
        cfg = _full_cell_cfg(cell, seed); k = 8
    elif cell.startswith("dose_fdbp_"):           # full-FT dose cell: fresh LoRA restudy, k=32
        fcfg = _full_cell_cfg(cell, seed)
        cfg = dataclasses.replace(fcfg, finetune_mode="lora", gradient_checkpointing=False, lr=3e-4); k = 32
    else:
        raise ValueError(cell)
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg, separate_full_base=False)
    if cell == "fdbp_full" or cell.startswith("dose_fdbp_"):
        T = _sets(fcfg, base, tok)
        _load_full_into_peft(tr, ckpt.ckpt_dir(fcfg, "realknow_interaction_postB"))
        init = str(OUT / "repairrank" / "_init" / f"{cell}_seed{seed}")
        ckpt.save(tr, init)                       # zero-init adapter on the full-FT weights
        rcfg = cfg
    else:
        T = _sets(cfg, base, tok)
        init = ckpt.ckpt_dir(cfg, "realknow_interaction_postB")
        kw = cfg.method_kwargs or {}
        rcfg = dataclasses.replace(cfg, lr=float(kw["cm_restudy_lr"])) if kw.get("cm_restudy_lr") else cfg
    reset = lambda: ckpt.load_into(tr, init)
    assert reset(), init
    return cfg, rcfg, base, ft, tr, tok, T, reset, k


def _lora_factors(tr):
    """Per LoRA module: (module, scale*B, A) as float32 tensors."""
    out = []
    for m in _lora_modules(tr):
        out.append((m, m.scaling["default"] * m.lora_B["default"].weight.detach().float().clone(),
                    m.lora_A["default"].weight.detach().float().clone()))
    return out


def _update_svd(before, after):
    """SVD of the per-module update dW_after - dW_before, via its low-rank factors."""
    import torch
    svds = []
    for (m, B0, A0), (_, B1, A1) in zip(before, after):
        L = torch.cat([B1, B0], dim=1)                 # d_out x 2r
        Rt = torch.cat([A1, -A0], dim=0).T             # d_in  x 2r
        Q1, R1 = torch.linalg.qr(L); Q2, R2 = torch.linalg.qr(Rt)
        Uc, S, Vch = torch.linalg.svd(R1 @ R2.T)
        svds.append((m, Q1 @ Uc, S, Q2 @ Vch.T))       # U: d_out x q, V: d_in x q
    return svds


def _apply_truncated(svds, r, sign=1.0):
    import torch
    with torch.no_grad():
        for m, U, S, V in svds:
            q = S.numel() if r is None else min(r, S.numel())
            delta = (U[:, :q] * S[:q]) @ V[:, :q].T
            W = m.base_layer.weight
            W.add_((sign * delta).to(W.dtype))


def _subspace_overlap(svds_a, svds_b, r=4):
    """Mean over modules of ||U_a^T U_b||_F^2 / r for the top-r left singular vectors."""
    vals = []
    for (_, Ua, _, _), (_, Ub, _, _) in zip(svds_a, svds_b):
        q = min(r, Ua.shape[1], Ub.shape[1])
        vals.append(float(((Ua[:, :q].T @ Ub[:, :q]) ** 2).sum() / q))
    return float(np.mean(vals))


def repairrank(cell: str, seed: int, force=False):
    """How many dimensions does the repairing update need? Per module, keep the top-r singular
    components of the restudy update (r in 1..16, plus full) and measure the A-B gap it restores."""
    import torch
    out = OUT / "repairrank" / f"{cell}_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    cfg, rcfg, base, ft, tr, tok, T, reset, k = _rr_setup(cell, seed)
    ev = lambda: {x: _eval_open(ft, T[x], cfg)["greedy"] for x in "AB"}
    res = {"mode": f"repairrank:{cell}", "seed": seed, "k": k, "k0": ev(), "rows": [], "overlap_top4": {}}
    before = _lora_factors(tr)
    mods = _lora_modules(tr)
    snapshot = [m.base_layer.weight.detach().cpu().clone() for m in mods]   # exact restore, no bf16 drift
    def restore():
        with torch.no_grad():
            for m, w in zip(mods, snapshot):
                m.base_layer.weight.copy_(w.to(m.base_layer.weight.device))
    arms = {"wikitext": wikitext_task(seed, T["nC"]), "C_true": T["C"], "direct_A": T["A"]}
    svd_by_arm = {}
    for arm, task in arms.items():
        assert reset()
        _train(tr, tok, task, rcfg, k, seed + k)
        full = ev()
        after = _lora_factors(tr)
        svds = _update_svd(before, after)
        svd_by_arm[arm] = [(m, U.cpu(), S.cpu(), V.cpu()) for m, U, S, V in svds]
        energy = [float((S[:4] ** 2).sum() / (S ** 2).sum().clamp_min(1e-12)) for _, _, S, _ in svds]
        res["rows"].append({"arm": arm, "rank": "full_adapter", **full,
                            "top4_energy_mean": float(np.mean(energy))})
        assert reset()                          # back to the post-interference adapter
        for r in RR_RANKS + [None]:
            _apply_truncated(svds, r, +1.0)
            row = {"arm": arm, "rank": r if r is not None else "full", **ev()}
            restore()
            res["rows"].append(row)
            logger.info("[repairrank %s %d] %-9s rank=%-4s A=%.3f B=%.3f", cell, seed, arm,
                        row["rank"], row["A"], row["B"])
            atomic_write(out.with_suffix(".partial.json"), res)
        del svds, after
        torch.cuda.empty_cache()
    for a, b in (("wikitext", "C_true"), ("wikitext", "direct_A"), ("C_true", "direct_A")):
        sa = [(m, U.cuda(), S, V) for m, U, S, V in svd_by_arm[a]]
        sb = [(m, U.cuda(), S, V) for m, U, S, V in svd_by_arm[b]]
        res["overlap_top4"][f"{a}_vs_{b}"] = _subspace_overlap(sa, sb, 4)
        del sa, sb
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


# ------------------------------------------------------------------ second review (2026-12-13)
def _rr_cfg(cell: str, seed: int):
    """Config and post-interference adapter path of a LoRA cell (no model building)."""
    cfg = load_cfg(HEADLINE_CFG, seed=seed) if cell == "dbp_lora" else _full_cell_cfg("llama3b_lora_agnews", seed)
    return cfg, ckpt.ckpt_dir(cfg, "realknow_interaction_postB")


def _ev_AB(ft, T, cfg):
    return {x: _eval_open(ft, T[x], cfg)["greedy"] for x in "AB"}


def _with_weights(mods):
    """Exact snapshot/restore of the base weights of the given LoRA modules."""
    import torch
    snap = [m.base_layer.weight.detach().cpu().clone() for m in mods]
    def restore():
        with torch.no_grad():
            for m, w in zip(mods, snap):
                m.base_layer.weight.copy_(w.to(m.base_layer.weight.device))
    return restore


def fictwiki(seed: int, force=False):
    """WikiText restudy on randomly assigned FICTIONAL facts (cannot be inferred from Wikipedia).
    Reuses the semantic-holdout post-interference checkpoints (LoRA DBpedia interference);
    evaluation uses the held-out fourth wording."""
    import torch
    from .data.synthfacts import build_entity_splits, build_semantic_fact_task
    out = OUT / "fictwiki" / f"seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    cfg = load_cfg("configs/semantic_holdout_llama3b.yaml", seed=seed)
    _seed_everything(seed)
    sp = build_entity_splits(seed, n_per_split=int(cfg.method_kwargs.get("sh_entities_per_set", 30)))
    T = {"A": build_semantic_fact_task("semantic_holdout_A", sp["acquired"], "acquisition"),
         "B": build_semantic_fact_task("semantic_holdout_B", sp["novice"], "acquisition")}
    C = build_semantic_fact_task("semantic_holdout_restudy_C", sp["interference"], "restoration")
    base, ft, tr, tok = build_models(cfg)
    init = ckpt.ckpt_dir(cfg, "semantic_holdout_postB")
    reset = lambda: ckpt.load_into(tr, init)
    assert reset(), init
    nC = len(C.sft_examples)
    wiki = wikitext_task(seed, nC)
    res = {"mode": "fictwiki", "seed": seed, "k0": _ev_AB(ft, T, cfg), "rows": []}
    params = [p for p in tr.parameters() if p.requires_grad]
    for arm, task, ks in (("wikitext", wiki, [4, 8, 16, 32]), ("C_restudy", C, [8])):
        for k in ks:
            assert reset()
            p0 = [p.detach().clone() for p in params]
            _train(tr, tok, task, cfg, k, seed + k)
            row = {"arm": arm, "k": k, **_ev_AB(ft, T, cfg)}
            res["rows"].append(row)
            logger.info("[fictwiki %d] %s k=%d A=%.3f B=%.3f", seed, arm, k, row["A"], row["B"])
            if arm == "wikitext" and k == 8:              # random update, same per-tensor norm
                delta = [(p.detach() - q) for p, q in zip(params, p0)]
                assert reset()
                g = torch.Generator(device="cpu").manual_seed(seed)
                with torch.no_grad():
                    for p, dlt in zip(params, delta):
                        r = torch.randn(p.shape, generator=g).to(p.device, p.dtype)
                        p.add_(r * (dlt.float().norm() / r.float().norm().clamp_min(1e-12)).to(p.dtype))
                res["rows"].append({"arm": "random_norm_matched", "k": 8, **_ev_AB(ft, T, cfg)})
                del delta
            del p0
            atomic_write(out.with_suffix(".partial.json"), res)
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


def rankrestudy(cell: str, seed: int, force=False):
    """Restudy trained AT rank r from the start (fresh rank-r LoRA on the merged post-interference
    weights), instead of truncating a successful update afterwards. r in {1, 4, 64}."""
    from peft import LoraConfig, get_peft_model
    from .decode import ModelWrapper
    out = OUT / "rankrestudy" / f"{cell}_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    cfg, rcfg, base, ft, tr, tok, T, reset, k = _rr_setup(cell, seed)
    arms = (("direct_A", T["A"]), ("direct_B", T["B"])) if cell == "alp_lora" else (("wikitext", wikitext_task(seed, T["nC"])),)
    merged = tr.merge_and_unload()
    res = {"mode": f"rankrestudy:{cell}", "seed": seed, "k": k, "rows": []}
    for r in (1, 4, 64):
        pm = get_peft_model(merged, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0,
                                               target_modules=cfg.lora_target_modules, task_type="CAUSAL_LM"))
        w = ModelWrapper(cfg.model_name, model=pm, tokenizer=tok, device="cuda"); w.gen_batch_size = cfg.gen_batch_size
        init = str(OUT / "rankrestudy" / "_init" / f"{cell}_seed{seed}_r{r}")
        ckpt.save(pm, init)
        if r == 1:
            res["k0"] = _ev_AB(w, T, cfg)
        for arm, task in arms:
            assert ckpt.load_into(pm, init)
            _train(pm, tok, task, dataclasses.replace(rcfg, gradient_checkpointing=False), k, seed + k)
            row = {"arm": arm, "rank": r, **_ev_AB(w, T, cfg)}
            res["rows"].append(row)
            logger.info("[rankrestudy %s %d] r=%d %s A=%.3f B=%.3f", cell, seed, r, arm, row["A"], row["B"])
            atomic_write(out.with_suffix(".partial.json"), res)
        merged = pm.unload()
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


def _rank_delta(before, after, r=4):
    """Top-r factors of each module's update: list of (U_r * S_r, V_r) on CPU."""
    return [((U[:, :r] * S[:r]).cpu(), V[:, :r].cpu()) for _, U, S, V in _update_svd(before, after)]


def transfer(cell: str, seed: int, force=False):
    """Does the rank-4 WikiText repair of one model restore the taught facts of ANOTHER model?
    Recipient: (cell, seed). Donors: same cell / other seed (different fact sets), other LoRA
    classification task / same seed. Controls: the recipient's own rank-4 repair, and a random
    rank-4 update with the donor's per-module norm. Also: the recipient's direct-A update
    projected onto its own WikiText top-4 subspace."""
    import torch
    out = OUT / "transfer" / f"{cell}_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    cfg, rcfg, base, ft, tr, tok, T, reset, k = _rr_setup(cell, seed)
    mods = _lora_modules(tr); restore = _with_weights(mods)
    other = {42: 43, 43: 44, 44: 46, 46: 47, 47: 42}[seed]
    donors = {"self": (cell, seed), "other_seed": (cell, other),
              "other_task": ("agn_lora" if cell == "dbp_lora" else "dbp_lora", seed)}
    res = {"mode": f"transfer:{cell}", "seed": seed, "k": k, "donors": donors, "k0": _ev_AB(ft, T, cfg), "rows": []}

    def apply(deltas, sign=1.0):
        with torch.no_grad():
            for m, (US, V) in zip(mods, deltas):
                W = m.base_layer.weight
                W.add_((sign * (US.to(W.device) @ V.to(W.device).T)).to(W.dtype))

    def donor_delta(dcell, dseed):
        _, dinit = _rr_cfg(dcell, dseed)
        assert ckpt.load_into(tr, dinit), dinit
        b = _lora_factors(tr)
        _train(tr, tok, wikitext_task(dseed, T["nC"]), rcfg, k, dseed + k)
        return _rank_delta(b, _lora_factors(tr))

    for name, (dcell, dseed) in donors.items():
        d = donor_delta(dcell, dseed)
        assert reset(); restore()
        apply(d)
        row = {"donor": name, "donor_cell": dcell, "donor_seed": dseed, **_ev_AB(ft, T, cfg)}
        restore()
        res["rows"].append(row)
        logger.info("[transfer %s %d] donor=%s A=%.3f B=%.3f", cell, seed, name, row["A"], row["B"])
        if name == "other_seed":                         # random rank-4 update, donor's per-module norms
            g = torch.Generator(device="cpu").manual_seed(seed)
            rnd = []
            for US, V in d:
                Ur = torch.randn(US.shape, generator=g); Vr = torch.linalg.qr(torch.randn(V.shape, generator=g))[0]
                scale = (US @ V.T).norm() / (Ur @ Vr.T).norm().clamp_min(1e-12)
                rnd.append((Ur * scale, Vr))
            apply(rnd); res["rows"].append({"donor": "random_rank4", **_ev_AB(ft, T, cfg)}); restore()
        atomic_write(out.with_suffix(".partial.json"), res)
        del d
        torch.cuda.empty_cache()
    # projection: recipient's direct-A update restricted to its own WikiText top-4 subspace
    assert reset(); b = _lora_factors(tr)
    _train(tr, tok, wikitext_task(seed, T["nC"]), rcfg, k, seed + k)
    w_svd = [(U[:, :4].cpu(), V[:, :4].cpu()) for _, U, S, V in _update_svd(b, _lora_factors(tr))]
    assert reset(); b = _lora_factors(tr)
    _train(tr, tok, T["A"], rcfg, k, seed + k)
    d_svd = [(U.cpu(), S.cpu(), V.cpu()) for _, U, S, V in _update_svd(b, _lora_factors(tr))]
    assert reset(); restore()
    proj = []
    for (Uw, Vw), (Ud, Sd, Vd) in zip(w_svd, d_svd):
        M = (Uw.T @ Ud) * Sd @ (Vd.T @ Vw)                 # 4x4
        proj.append((Uw @ M, Vw))
    apply(proj); res["rows"].append({"donor": "directA_projected_on_wiki4", **_ev_AB(ft, T, cfg)}); restore()
    full_dir = [(Ud * Sd, Vd) for Ud, Sd, Vd in d_svd]
    apply(full_dir); res["rows"].append({"donor": "directA_full", **_ev_AB(ft, T, cfg)}); restore()
    logger.info("[transfer %s %d] %s", cell, seed, res["rows"][-2:])
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


def lrsens(cell: str, seed: int, lr: float, force=False):
    """Restoration curves at another restudy learning rate (default recipe: 3e-4)."""
    out = OUT / "lrsens" / f"{cell}_lr{lr:g}_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    cfg, rcfg, base, ft, tr, tok, T, reset, k = _rr_setup(cell, seed)
    rcfg = dataclasses.replace(rcfg, lr=lr)
    res = {"mode": f"lrsens:{cell}", "seed": seed, "lr": lr, "k0": _ev_AB(ft, T, cfg), "rows": []}
    for arm, task in (("wikitext", wikitext_task(seed, T["nC"])), ("direct_A", T["A"]), ("direct_B", T["B"])):
        for kk in (8, 32, 64):
            assert reset()
            _train(tr, tok, task, rcfg, kk, seed + kk)
            row = {"arm": arm, "k": kk, **_ev_AB(ft, T, cfg)}
            res["rows"].append(row)
            logger.info("[lrsens %s lr=%g %d] %s k=%d A=%.3f B=%.3f", cell, lr, seed, arm, kk, row["A"], row["B"])
            atomic_write(out.with_suffix(".partial.json"), res)
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


# ------------------------------------------------------------------ panel review (2026-12-14)
def rankbase(cell: str, seed: int, force=False):
    """Baseline for 'the repair is low-rank'. Does rank-r truncation keep most of ANY effect of a
    k-step restudy update? Per arm, alongside the A-B gap, the update's loss reduction on its own
    training examples (its generic effect) and on held-out WikiText, at r in {1, 4, 16, full}."""
    import torch
    from .loss_geometry import _mean_loss
    out = OUT / "rankbase" / f"{cell}_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    cfg, rcfg, base, ft, tr, tok, T, reset, k = _rr_setup(cell, seed)
    wt = wikitext_task(seed, T["nC"])
    seen = set(wt.sft_examples)
    held = [x for x in wikitext_task(seed + 7777, 400).sft_examples if x not in seen][:64]
    loss = lambda ex: _mean_loss(tr, tok, ex, cfg)
    ev = lambda: {x: _eval_open(ft, T[x], cfg)["greedy"] for x in "AB"}
    res = {"mode": f"rankbase:{cell}", "seed": seed, "k": k, "k0": ev(), "rows": []}
    before = _lora_factors(tr)
    mods = _lora_modules(tr)
    restore = _with_weights(mods)
    arms = {"wikitext": wt, "C_true": T["C"], "direct_A": T["A"], "direct_B": T["B"]}
    held0 = loss(held)
    for arm, task in arms.items():
        own = list(task.sft_examples)[:64]
        assert reset()
        own0 = loss(own)
        _train(tr, tok, task, rcfg, k, seed + k)
        after = _lora_factors(tr)
        svds = _update_svd(before, after)
        energy = [float((S[:4] ** 2).sum() / (S ** 2).sum().clamp_min(1e-12)) for _, _, S, _ in svds]
        res["rows"].append({"arm": arm, "rank": "full_adapter", **ev(), "own": own0 - loss(own),
                            "held": held0 - loss(held), "top4_energy_mean": float(np.mean(energy))})
        assert reset()
        for r in (1, 4, 16, None):
            _apply_truncated(svds, r, +1.0)
            row = {"arm": arm, "rank": r if r is not None else "full", **ev(),
                   "own": own0 - loss(own), "held": held0 - loss(held), "own0": own0, "held0": held0}
            restore()
            res["rows"].append(row)
            logger.info("[rankbase %s %d] %-9s r=%-4s A=%.3f B=%.3f dOwn=%.4f dHeld=%.4f", cell, seed, arm,
                        row["rank"], row["A"], row["B"], row["own"], row["held"])
            atomic_write(out.with_suffix(".partial.json"), res)
        del svds, after
        torch.cuda.empty_cache()
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


def instructchat(pair: str, seed: int, force=False):
    """Release instruct models scored with their own chat template, per item, before and after
    WikiText restudy (k=8, 32), so A can be restricted to items that fail under the template too."""
    import torch
    from .resub_side import PAIRS, _cfg_for
    from .data.realknow import load_realknow_pool
    from .resub_side import POOL_N, POOL_SEED
    out = OUT / "instructchat" / f"{pair}_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time()
    prev = json.loads(Path(f"results/recoverable_forgetting/resub_side/instruct/{pair}_seed{seed}.json").read_text())
    pool = {str(it["id"]): it for it in load_realknow_pool(POOL_SEED, POOL_N)}
    A = [pool[i] for i in prev["A_ids"]]; B = [pool[i] for i in prev["B_ids"]]
    tA, tB = build_qa_task("ic_A", A), build_qa_task("ic_B", B)
    cfg = _cfg_for(PAIRS[pair][1], seed)
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg, separate_full_base=False)
    init = str(OUT / "instructchat" / "_init" / f"{pair}_seed{seed}")
    ckpt.save(tr, init)

    def chat(items):
        hits = []
        for it in items:
            msgs = [{"role": "user", "content": f"Answer with a short phrase only. {it['question'].strip()}"}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(next(tr.parameters()).device)
            with torch.no_grad():
                gen = tr.generate(**ids, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
            hits.append(bool(_match(it, tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))))
        return hits

    def snap():
        return {"raw_A": _eval_open(ft, tA, cfg)["per_item"], "raw_B": _eval_open(ft, tB, cfg)["per_item"],
                "chat_A": chat(A), "chat_B": chat(B)}
    res = {"mode": f"instructchat:{pair}", "seed": seed, "k0": snap(), "rows": []}
    logger.info("[instructchat %s %d] k0 chatA=%.3f chatB=%.3f", pair, seed,
                np.mean(res["k0"]["chat_A"]), np.mean(res["k0"]["chat_B"]))
    for k in (8, 32):
        assert ckpt.load_into(tr, init)
        _train(tr, tok, wikitext_task(seed, len(A)), cfg, k, seed + k)
        res["rows"].append({"arm": "wikitext", "k": k, **snap()})
        r = res["rows"][-1]
        logger.info("[instructchat %s %d] k=%d rawA=%.3f rawB=%.3f chatA=%.3f chatB=%.3f", pair, seed, k,
                    np.mean(r["raw_A"]), np.mean(r["raw_B"]), np.mean(r["chat_A"]), np.mean(r["chat_B"]))
        atomic_write(out.with_suffix(".partial.json"), res)
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


# ------------------------------------------------------------------ second panel (2026-12-17)
def chatrandom(pair: str, seed: int, force=False):
    """Control for instructchat: per-item chat-template readout after a random update with the same
    per-tensor norm as the WikiText k=8 update. Same items, seeds and template as instructchat."""
    import torch
    from .data.realknow import load_realknow_pool
    from .resub_side import PAIRS, POOL_N, POOL_SEED, _cfg_for
    out = OUT / "chatrandom" / f"{pair}_seed{seed}.json"
    if out.exists() and not force:
        return
    prev = json.loads(Path(f"results/recoverable_forgetting/resub_side/instruct/{pair}_seed{seed}.json").read_text())
    pool = {str(it["id"]): it for it in load_realknow_pool(POOL_SEED, POOL_N)}
    items = {"A": [pool[i] for i in prev["A_ids"]], "B": [pool[i] for i in prev["B_ids"]]}
    cfg = _cfg_for(PAIRS[pair][1], seed)
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg, separate_full_base=False)
    init = str(OUT / "chatrandom" / "_init" / f"{pair}_seed{seed}")
    ckpt.save(tr, init)
    params = [p for p in tr.parameters() if p.requires_grad]

    def chat(xs):
        hits = []
        for it in xs:
            msgs = [{"role": "user", "content": f"Answer with a short phrase only. {it['question'].strip()}"}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(params[0].device)
            with torch.no_grad():
                gen = tr.generate(**ids, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
            hits.append(_match(it, tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)))
        return hits
    snap = lambda: {f"chat_{x}": chat(items[x]) for x in "AB"}
    res = {"mode": f"chatrandom:{pair}", "seed": seed, "k0": snap(), "rows": []}
    p0 = [p.detach().clone() for p in params]
    _train(tr, tok, wikitext_task(seed, len(items["A"])), cfg, 8, seed + 8)
    norms = [(p.detach() - q).float().norm() for p, q in zip(params, p0)]
    for draw in range(3):
        assert ckpt.load_into(tr, init)
        g = torch.Generator(device="cpu").manual_seed(1000 * seed + draw)
        with torch.no_grad():
            for p, n in zip(params, norms):
                r = torch.randn(p.shape, generator=g).to(p.device)
                p.add_((r * (n / r.norm().clamp_min(1e-12))).to(p.dtype))
        res["rows"].append({"arm": "random_norm_matched", "k": 8, "draw": draw, **snap()})
        r = res["rows"][-1]
        logger.info("[chatrandom %s %d] draw %d chatA=%.3f chatB=%.3f", pair, seed, draw, np.mean(r["chat_A"]), np.mean(r["chat_B"]))
    atomic_write(out, res)


def labelmask(cell: str, seed: int, force=False):
    """Is a blocked fact only outcompeted by the class labels? At the post-interference state, forbid
    every class-label first token at the first generated position and reread A and B; also log the
    gold and best-label log-probs before and after k=8 WikiText restudy."""
    import torch
    from . import resub_map as m
    from .codebook_memory import _mean_logliks
    from .rebuttal_exps import DBPEDIA_LABELS
    out = OUT / "labelmask" / f"{cell}_seed{seed}.json"
    if out.exists() and not force:
        return
    cfg, rcfg, base, ft, tr, tok, T, reset, k = _rr_setup(cell, seed)
    labels = sorted(DBPEDIA_LABELS if cell == "dbp_lora" else m.CELLS["llama3b_lora_agnews"]["labels"])
    assert labels
    forms = {f"{sp}{w}" for l in labels for w in (l, l.capitalize(), l.upper()) for sp in ("", " ")}
    ban = sorted({tok(f, add_special_tokens=False)["input_ids"][0] for f in forms})

    def mask(step_start):
        def proc(ids, scores):
            if ids.shape[1] == step_start:
                scores = scores.clone(); scores[:, ban] = float("-inf")
            return scores
        return proc

    def read(task, masked):
        from transformers import LogitsProcessorList
        hits, txts = [], []
        for prompt, _ in task.eval_examples:
            ids = tok(prompt, return_tensors="pt").to(next(tr.parameters()).device); n = ids["input_ids"].shape[1]
            with torch.no_grad():
                gen = tr.generate(input_ids=ids["input_ids"], attention_mask=ids["attention_mask"],
                                  max_new_tokens=cfg.open_max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
                                  logits_processor=LogitsProcessorList([mask(n)] if masked else []))
            t = tok.decode(gen[0, n:], skip_special_tokens=True); txts.append(t); hits.append(bool(task.reward(prompt, t) > 0))
        return hits, txts

    def snap():
        o = {}
        for x in "AB":
            ex = list(T[x].eval_examples)
            gold = _mean_logliks(ft, [(p, " " + str(g)) for p, g in ex], cfg.seq_len, batch_size=8)
            flat = _mean_logliks(ft, [(p, " " + l.capitalize()) for p, _ in ex for l in labels], cfg.seq_len, batch_size=32)
            lab = np.array(flat).reshape(len(ex), len(labels)).max(1).tolist()
            plain, tp = read(T[x], False); masked, tm = read(T[x], True)
            banned = [tok(" " + str(g), add_special_tokens=False)["input_ids"][0] in ban for _, g in ex]
            o[x] = {"plain": plain, "masked": masked, "gold_lp": gold, "label_lp": lab, "gold_banned": banned, "text_masked": tm, "text": tp}
        return o
    assert reset()
    res = {"mode": f"labelmask:{cell}", "seed": seed, "k": 8, "n_ban": len(ban), "k0": snap()}
    _train(tr, tok, wikitext_task(seed, T["nC"]), rcfg, 8, seed + 8)
    res["wikitext8"] = snap()
    for w in ("k0", "wikitext8"):
        logger.info("[labelmask %s %d] %s %s", cell, seed, w,
                    {x: (round(np.mean(res[w][x]["plain"]), 3), round(np.mean(res[w][x]["masked"]), 3),
                         round(np.mean(res[w][x]["gold_lp"]), 2), round(np.mean(res[w][x]["label_lp"]), 2)) for x in "AB"})
    atomic_write(out, res)


def _match(item, text):
    from .data.realknow import answer_verifier
    return bool(answer_verifier(list(item["answers"]))(text))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["freshlora", "fullrestudy", "mechanism", "instructctl", "crossed", "repairrank", "fictwiki", "rankrestudy", "transfer", "lrsens", "rankbase", "instructchat", "chatrandom", "labelmask"])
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
    elif a.mode == "repairrank":
        repairrank(a.cell, a.seed, a.force)
    elif a.mode == "fictwiki":
        fictwiki(a.seed, a.force)
    elif a.mode == "rankrestudy":
        rankrestudy(a.cell, a.seed, a.force)
    elif a.mode == "transfer":
        transfer(a.cell, a.seed, a.force)
    elif a.mode == "lrsens":
        lrsens(a.cell, a.seed, a.lr, a.force)
    elif a.mode == "rankbase":
        rankbase(a.cell, a.seed, a.force)
    elif a.mode == "instructchat":
        instructchat(a.pair, a.seed, a.force)
    elif a.mode == "chatrandom":
        chatrandom(a.pair, a.seed, a.force)
    elif a.mode == "labelmask":
        labelmask(a.cell, a.seed, a.force)
    else:
        crossed(a.acq, a.interf, a.seed, a.force)


if __name__ == "__main__":
    main()
