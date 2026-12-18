"""Experiments answering the external reviews of 2026-12-17. Predictions were written down first in
research-evaluations/resubmission-plan-2026-12-06-results.md, section "External reviews (2026-12-17)".

fict : fictional facts carried from the DBpedia anchor to severe LoRA Alpaca and full-FT DBpedia.
       Adds (i) an exposure-matched control: entities E are taught with two of four attributes, chosen at
       random; the other two have a familiar name and familiar answer words but no taught binding, and
       (ii) two restorers that are not Wikipedia (Yelp reviews, AG News text).
mech : LoRA DBpedia anchor, acquisition rerun so the post-acquisition adapter is available. Alignment of the
       WikiText repair with the reverse of the INTERFERENCE-ONLY update (and of the whole adapter, as before),
       plus functional tests: an equal-norm step back towards post-acquisition, and the repair with its
       component along that direction removed.
util : held-out functionality of the map's checkpoints, against the base model.

Usage: python -m recoverable_forgetting.resub_revision MODE --seed S [--cell C]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import checkpoint as ckpt
from .codebook_memory import _mean_logliks
from .data.tasks import NewTask, load_task
from .facts_memory import _eval_open, _train
from .pipeline import _eval_new_task, _seed_everything, build_models
from .rebuttal_exps import (HEADLINE_CFG, _generative_cfg, _register_generative, atomic_write, load_cfg,
                            readout, wikitext_task)
from .resub_review import _full_cell_cfg, _lora_modules, _sets

logger = logging.getLogger("recoverable_forgetting.resub_revision")
OUT = Path("results/recoverable_forgetting/resub_revision")


# ------------------------------------------------------------------ fict
FICT = {"dbp_lora": dict(task="dbpedia", steps=400, lr=3e-4, full=False),
        "alp_lora": dict(task="alpaca", steps=800, lr=1e-3, full=False),
        "fdbp_full": dict(task="dbpedia", steps=400, lr=1e-4, full=True)}
N_ENT = 30            # entities in A, B, C (120 facts each)
N_E = 60              # entities in E (120 taught + 120 untaught facts)
ACQ_STEPS = 900       # five passes over the 720 acquisition examples, as in the original fictional study


def _text_restorer(name: str, seed: int, n: int) -> NewTask:
    """Plain-text continuation from a non-Wikipedia corpus, same format as the WikiText restorer."""
    from datasets import load_dataset
    ds = load_dataset({"yelp": "yelp_review_full", "news": "ag_news"}[name], split="test")
    a, b = {"yelp": (40, 40), "news": (15, 40)}[name]
    idx = list(range(len(ds))); random.Random(seed + 9202).shuffle(idx)
    sft = []
    for i in idx:
        w = ds[i]["text"].replace("\\n", " ").split()
        if len(w) >= a + (b if name == "yelp" else 15):
            sft.append((" ".join(w[:a]), " " + " ".join(w[a:a + b])))
        if len(sft) == n:
            break
    return NewTask(name=f"{name}_restorer", sft_examples=sft, rl_prompts=[p for p, _ in sft],
                   reward=lambda p, c: 0.0, eval_examples=sft[:8], metric="match")


def _fict_sets(seed: int):
    from .data import synthfacts as sf
    sp = sf.build_entity_splits(seed, n_per_split=N_ENT)
    ents = {"A": sp["acquired"], "B": sp["novice"], "C": sp["interference"]}
    used = {n for v in ents.values() for n, _ in v}
    rng = random.Random(seed + 777001)
    free = [n for n in sf._unique_names(rng, 1600) if n not in used][:N_E]
    E = [(n, {a: rng.choice(v) for a, v in sf.ATTRIBUTE_VALUES.items()}) for n in free]
    taught = {n: set(rng.sample(list(sf.ATTRIBUTES), 2)) for n in free}

    def task(x, view):
        if x in ents:
            return sf.build_semantic_fact_task(f"fict_{x}", ents[x], view)
        t = sf.build_semantic_fact_task(f"fict_{x}", E, view)
        want = {(n, a) for n, _ in E for a in sf.ATTRIBUTES if (a in taught[n]) == (x == "Et")}
        views = [view] if isinstance(view, str) else list(view)
        tr = {sf.semantic_fact_prompt(n, a, v) for n, a in want for v in views}
        ev = {sf.semantic_fact_prompt(n, a, "evaluation") for n, a in want}
        t.sft_examples = [q for q in t.sft_examples if q[0] in tr]
        t.rl_prompts = [p for p, _ in t.sft_examples]
        t.eval_examples = [q for q in t.eval_examples if q[0] in ev]
        return t
    return task, {n: sorted(v) for n, v in taught.items()}


def fict(cell: str, seed: int, force=False):
    out = OUT / "fict" / f"{cell}_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time(); _register_generative(); c = FICT[cell]
    acq_lr = 5e-5 if c["full"] else 3e-4
    over = dict(seed=seed, task=c["task"], n_train_steps=c["steps"], lr=c["lr"], output_dir=str(OUT / "fict_ckpt" / cell))
    if c["full"]:
        over.update(finetune_mode="full", gradient_checkpointing=True)
    cfg = load_cfg("configs/semantic_holdout_llama3b.yaml", **over)
    rcfg = dataclasses.replace(cfg, lr=acq_lr)
    _seed_everything(seed)
    task, taught = _fict_sets(seed)
    SETS = ("A", "B", "Et", "Eu")                # Et: taught bindings of E; Eu: its untaught bindings
    ev = {x: task(x, "acquisition") for x in SETS}; rs = {x: task(x, "restoration") for x in SETS + ("C",)}
    acq = [task(x, ("acquisition", "acquisition_alt")) for x in ("A", "C", "Et")]
    phase = acq[0]; phase.sft_examples = [q for t in acq for q in t.sft_examples]
    phase.rl_prompts = [p for p, _ in phase.sft_examples]
    assert all(len(ev[x].eval_examples) == 120 == len(rs[x].sft_examples) for x in SETS) and len(phase.sft_examples) == 720
    evp = {p for t in ev.values() for p, _ in t.eval_examples}
    assert not evp & {p for t in list(rs.values()) + [phase] for p, _ in t.sft_examples}
    _, ft, tr, tok = build_models(cfg, separate_full_base=False)
    rd = lambda: {x: readout(ft, ev[x], cfg, False) for x in SETS}
    acc = lambda names=SETS: {x: _eval_open(ft, ev[x], cfg)["greedy"] for x in names}
    res = {"mode": "fict", "cell": cell, "seed": seed, "recipe": c, "acq_steps": ACQ_STEPS, "taught_attributes": taught}
    _train(tr, tok, phase, rcfg, ACQ_STEPS, seed)
    res["postA"] = acc()
    itask = load_task(cfg.task, n=cfg.n_train_examples, seed=seed)
    _train(tr, tok, itask, cfg, cfg.n_train_steps, seed)
    res["util"] = _eval_new_task(ft, itask, dataclasses.replace(cfg, max_new_tokens=32))
    init = str(OUT / "fict_ckpt" / cell / f"seed{seed}"); ckpt.save(tr, init)
    res["k0"] = rd(); res["rows"] = []
    logger.info("[fict %s %d] postA %s util %.2f k0 %s", cell, seed, res["postA"], res["util"],
                {x: round(v["greedy"], 3) for x, v in res["k0"].items()})
    shared = {"wikitext": (wikitext_task(seed, 120), [8, 16, 32]), "yelp": (_text_restorer("yelp", seed, 120), [8, 32]),
              "news": (_text_restorer("news", seed, 120), [8, 32]), "C_restudy": (rs["C"], [8, 32])}
    for arm, (t, ks) in shared.items():
        for k in ks:
            assert ckpt.load_into(tr, init)
            _train(tr, tok, t, rcfg, k, seed + k)
            res["rows"].append({"arm": arm, "k": k, **acc()}); logger.info("[fict %s %d] %s", cell, seed, res["rows"][-1])
            atomic_write(out.with_suffix(".partial.json"), res)
    for k in (8, 16, 32):
        row = {"arm": "direct", "k": k}
        for x in SETS:
            assert ckpt.load_into(tr, init)
            _train(tr, tok, rs[x], rcfg, k, seed + k)
            row.update(acc((x,)))
        res["rows"].append(row); logger.info("[fict %s %d] %s", cell, seed, row)
        atomic_write(out.with_suffix(".partial.json"), res)
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)
    if c["full"]:
        shutil.rmtree(init)                      # 6 GB each; reproducible from the recipe


# ------------------------------------------------------------------ mech
def _factors(tr):
    import torch
    with torch.no_grad():
        return [(m.scaling["default"], m.lora_B["default"].weight.detach().float().clone(),
                 m.lora_A["default"].weight.detach().float().clone()) for m in _lora_modules(tr)]


def _dot(x, y) -> float:
    """<dW_x, dW_y> summed over modules, from the factors."""
    return sum(float(sx * sy * ((By.double().T @ Bx.double()) * (Ay.double() @ Ax.double().T)).sum())
               for (sx, Bx, Ax), (sy, By, Ay) in zip(x, y))


class _Shift:
    """Adds coef * (dW_post-acquisition - dW_post-interference) to every LoRA module, exactly."""
    def __init__(self, tr, a, b, coef):
        self.h = []
        for m, (s, Ba, Aa), (_, Bb, Ab) in zip(_lora_modules(tr), a, b):
            def f(mod, inp, outp, s=s, Ba=Ba, Aa=Aa, Bb=Bb, Ab=Ab):
                x = inp[0].float()
                return outp + (coef * s * ((x @ Aa.T) @ Ba.T - (x @ Ab.T) @ Bb.T)).to(outp.dtype)
            self.h.append(m.register_forward_hook(f))
    def __enter__(self): return self
    def __exit__(self, *_):
        for h in self.h: h.remove()


def mech(seed: int, force=False):
    out = OUT / "mech" / f"dbp_lora_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time(); cfg = load_cfg(HEADLINE_CFG, seed=seed); kw = cfg.method_kwargs or {}
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg)
    T = _sets(cfg, base, tok)
    phase = dataclasses.replace(T["A"], sft_examples=T["A"].sft_examples + T["C"].sft_examples)
    ev = lambda: {x: _eval_open(ft, T[x], cfg)["greedy"] for x in "AB"}
    acfg = dataclasses.replace(cfg, lr=float(kw["cm_acquire_lr"])) if kw.get("cm_acquire_lr") else cfg
    _train(tr, tok, phase, acfg, int(kw.get("rk_phase_a_steps", 600)), seed)
    a = _factors(tr); res = {"mode": "mech", "seed": seed, "postA": ev(), "rows": []}
    ckpt.save(tr, str(OUT / "mech_ckpt" / f"postA_seed{seed}"))
    _train(tr, tok, load_task(cfg.task, n=cfg.n_train_examples, seed=seed), cfg, cfg.n_train_steps, seed)
    b = _factors(tr); init = str(OUT / "mech_ckpt" / f"postB_seed{seed}"); ckpt.save(tr, init); res["k0"] = ev()
    assert ckpt.load_into(tr, ckpt.ckpt_dir(cfg, "realknow_interaction_postB"))
    o = _factors(tr); bb, oo, bo = _dot(b, b), _dot(o, o), _dot(b, o)
    res["rerun_vs_saved_postB"] = {"rel_dist": max(bb + oo - 2 * bo, 0) ** .5 / oo ** .5, "cos": bo / (bb * oo) ** .5}
    aa, ab = _dot(a, a), _dot(a, b); vv = aa + bb - 2 * ab                 # v = dW_a - dW_b = -(interference update)
    res["norms"] = {"acq": aa ** .5, "total": bb ** .5, "interference": vv ** .5,
                    "cos_acq_interference": (ab - aa) / (aa * vv) ** .5}
    logger.info("[mech %d] postA %s k0 %s %s %s", seed, res["postA"], res["k0"], res["norms"], res["rerun_vs_saved_postB"])
    with _Shift(tr, a, b, 1.0):
        assert ckpt.load_into(tr, init); res["full_reversal_check"] = ev()     # must reproduce postA
    rcfg = dataclasses.replace(cfg, lr=float(kw["cm_restudy_lr"])) if kw.get("cm_restudy_lr") else cfg
    for arm, task in (("wikitext", wikitext_task(seed, T["nC"])), ("direct_A", T["A"])):
        for k in (8, 32):
            assert ckpt.load_into(tr, init)
            _train(tr, tok, task, rcfg, k, seed + k)
            r = _factors(tr); rr, ra, rb = _dot(r, r), _dot(r, a), _dot(r, b)
            uu = rr + bb - 2 * rb; uv = ra - rb - ab + bb; ut = bb - rb           # u = dW_r - dW_b
            row = {"arm": arm, "k": k, **ev(), "u_norm": uu ** .5, "cos_vs_minus_interference": uv / (uu * vv) ** .5,
                   "cos_vs_minus_total": ut / (uu * bb) ** .5, "coef_along": uv / vv}
            if arm == "wikitext":
                with _Shift(tr, a, b, -uv / vv):
                    row["without_reversal_component"] = ev()
                assert ckpt.load_into(tr, init)
                with _Shift(tr, a, b, (uu / vv) ** .5):
                    row["equal_norm_reversal"] = ev()
            res["rows"].append(row); logger.info("[mech %d] %s", seed, row)
            atomic_write(out.with_suffix(".partial.json"), res)
    res["wall_time_sec"] = time.time() - t0
    atomic_write(out, res)


# ------------------------------------------------------------------ util
UTIL = ["dbp", "agn", "fdbp", "qdbp", "alp", "falp", "qalp", "cpt", "mbpp", "gsm", "dpo"]
MAPCELL = {"agn": "llama3b_lora_agnews", "fdbp": "llama3b_full_dbpedia", "qdbp": "qwen4b_lora_dbpedia",
           "falp": "llama3b_full_alpaca", "qalp": "qwen4b_lora_alpaca", "cpt": "llama3b_lora_cpt",
           "mbpp": "llama3b_lora_mbpp", "gsm": "llama3b_lora_gsm8k", "dpo": "llama3b_lora_dpo"}


def _heldout_classification(task: str, seed: int, trained: set, n=256) -> NewTask:
    """Rows of the source split whose prompt is not among the interfering task's training prompts."""
    from datasets import load_dataset
    from .data.classification import _DATASETS, _label_verifier, _prompt
    path, _, split, fields, lab, names = _DATASETS[task]
    ds = load_dataset(path, split=split); rng = random.Random(seed + 515)
    ex, ver = [], {}
    for i in rng.sample(range(len(ds)), 4 * n):
        r = ds[i]; p = _prompt(" ".join(str(r[f]) for f in fields), names)
        if p in trained or p in ver:
            continue
        if len(ex) == n:
            break
        g = names[int(r[lab])]
        ex.append((p, g)); ver[p] = _label_verifier(g, names)
    return NewTask(name=f"{task}_heldout", sft_examples=ex, rl_prompts=[p for p, _ in ex],
                   reward=lambda p, c: float(ver[p](c)), eval_examples=ex, metric="match")


_LIMITS = ("import resource as r\nr.setrlimit(r.RLIMIT_CPU,(10,10));r.setrlimit(r.RLIMIT_FSIZE,(1<<20,1<<20));"
           "r.setrlimit(r.RLIMIT_AS,(4<<30,4<<30))\n")


def _passes(gen: str, ref: str, test: str) -> bool:
    """MBPP+ tests on a completion, in a separate process with no inherited environment."""
    code = re.split(r"\n### |\n```\s*$|\nif __name__", gen)[0].replace("```python", "").replace("```", "")
    defs = re.findall(r"^def\s+(\w+)\s*\(", code, flags=re.M)
    want = [d for d in re.findall(r"^def\s+(\w+)\s*\(", ref, flags=re.M) if re.search(rf"\b{d}\b", test)]
    if not defs or not want:
        return False
    alias = "" if want[-1] in defs else f"\n{want[-1]} = {defs[-1]}\n"   # the prompt does not give the name
    with tempfile.TemporaryDirectory() as d:
        try:
            Path(d, "t.py").write_text(_LIMITS + code + alias + "\n" + test)
            return subprocess.run([sys.executable, "-I", "t.py"], cwd=d, timeout=30,
                                  env={"HOME": d, "PATH": "/usr/bin:/bin", "OPENBLAS_NUM_THREADS": "1"},
                                  stdin=subprocess.DEVNULL, capture_output=True).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def util(cell: str, seed: int, force=False):
    from . import resub_map as m
    out = OUT / "util" / f"{cell}_seed{seed}.json"
    if out.exists() and not force:
        return
    t0 = time.time(); _register_generative(); m._register_resub_tasks()
    cfg = (load_cfg(HEADLINE_CFG, seed=seed) if cell == "dbp" else
           _generative_cfg("alpaca", 800, seed, 1e-3, "alpaca_s800_lr0.001_acqfix_full") if cell == "alp" else
           _full_cell_cfg(MAPCELL.get(cell, cell), seed))
    post_b = ckpt.ckpt_dir(cfg, "realknow_interaction_postB"); assert ckpt.has_checkpoint(post_b), post_b
    _seed_everything(seed)
    base, ft, tr, tok = build_models(cfg, separate_full_base=False)
    n = cfg.n_train_examples; itask = load_task(cfg.task, n=n, seed=seed)
    wiki = wikitext_task(seed, 128).sft_examples
    ll = lambda mdl, pairs: float(np.mean(_mean_logliks(mdl, pairs, cfg.seq_len)))
    tests = None
    if cell == "mbpp":
        from datasets import load_dataset
        tests = {f"### Task:\n{r['prompt'].strip()}\n\n### Python code:": (r["code"], r["test"])
                 for r in load_dataset("evalplus/mbppplus", split="test")}
        ok = [_passes(tests[p][0], *tests[p]) for p, _ in itask.eval_examples]
        logger.info("[util] reference solutions passing: %.3f", np.mean(ok))

    def measure(mdl):
        r = {"wikitext_loglik": ll(mdl, wiki)}
        if cfg.task in ("dbpedia", "ag_news"):
            r["heldout_acc"] = _eval_new_task(mdl, _heldout_classification(cfg.task, seed, {p for p, _ in itask.sft_examples}), cfg, n_eval=256)
        elif cfg.task == "gsm8k":
            r["heldout_acc"] = _eval_new_task(mdl, itask, cfg)
        else:
            r["heldout_loglik"] = ll(mdl, itask.eval_examples)
        if cell == "dpo":                        # same shuffle, so examples n..n+128 were not trained on
            extra = load_task(cfg.task, n=n + 128, seed=seed).pref_examples[n:]
            s = lambda j: np.array(_mean_logliks(mdl, [(q[0], q[j]) for q in extra], cfg.seq_len))
            r["pref_margin_mean_token"] = float(np.mean(s(1) - s(2))); r["pref_acc"] = float(np.mean(s(1) > s(2)))
        if tests:
            g = [mdl.generate(p, temperature=0.0, n=1, max_new_tokens=256)[0] for p, _ in itask.eval_examples]
            r["tests_passed"] = float(np.mean([_passes(x, *tests[p]) for x, (p, _) in zip(g, itask.eval_examples)]))
            r["completions"] = g[:8]
        return r
    res = {"mode": "util", "cell": cell, "seed": seed, "task": cfg.task}
    if tests:
        res["reference_tests_passed"] = float(np.mean(ok))
    res["base"] = measure(base)
    assert ckpt.load_into(tr, post_b)
    res["post"] = measure(ft); res["wall_time_sec"] = time.time() - t0
    logger.info("[util %s %d] %s", cell, seed, {w: {k: v for k, v in res[w].items() if k != "completions"} for w in ("base", "post")})
    atomic_write(out, res)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["fict", "mech", "util"])
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--cell", default="dbp_lora"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"fict": lambda: fict(a.cell, a.seed, a.force), "mech": lambda: mech(a.seed, a.force), "util": lambda: util(a.cell, a.seed, a.force)}[a.mode]()
