"""ICLR-2027 rebuttal experiments (2026-11-10). See review/missing_experiments.md.

Modes
-----
restorers  : from the headline factorial's saved post-interference checkpoint,
             (i) k=0 readout of A/B/C: greedy completions, gold-answer mean
             token log-prob, DBpedia-label output rate (j6Ja W1/W3, cQku W1);
             (ii) restudy arms evaluated on A and B at k in budgets:
               C_true        acquired restorer C (anchor = headline disjoint cell)
               nq_open       cross-domain true QA (NaturalQuestions-open) (8Ba6 W3)
               const_answer  C questions, every answer "unknown"   (content-free QA)
               wikitext      plain encyclopedic LM text, no QA format (content-free)
zerostep   : k=0 gold log-prob + completions + label rate on the Fig.-4
             interference-depth checkpoints (j6Ja: zero-step baseline in Fig. 4).
article    : full randomized factorial with A/B/C drawn from DISJOINT SQuAD
             articles (j6Ja Q1).
generative : full (or interference-only) randomized factorial whose
             interference task is a generative SFT task (alpaca / yahoo_longform
             / gsm8k), for the severe-generative-forgetting gate (j6Ja Q2).
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

from .config import ExperimentConfig
from .data.realknow import _normalize, build_qa_task, load_realknow_pool, qa_prompt
from .data.tasks import TASKS, NewTask
from .facts_memory import _eval_open, _train
from .pipeline import _seed_everything, build_models
from . import checkpoint as ckpt

logger = logging.getLogger("recoverable_forgetting.rebuttal")
ROOT = Path("results/recoverable_forgetting")
OUT = ROOT / "rebuttal_20261110"
HEADLINE_CFG = "configs/realknow_llama3b_interaction.yaml"
DBPEDIA_LABELS = {"company", "school", "artist", "athlete", "politician",
                  "transportation", "building", "nature", "village", "animal",
                  "plant", "album", "film", "book"}


# ---------------------------------------------------------------- utilities
def load_cfg(path: str, **over) -> ExperimentConfig:
    d = yaml.safe_load(Path(path).read_text())
    mk = dict(d.get("method_kwargs") or {})
    mk.update(over.pop("method_kwargs", {}) or {})
    d["method_kwargs"] = mk
    d.update(over)
    return ExperimentConfig.from_dict(d)


def _token_f1(pred: str, ref: str) -> float:
    p, r = _normalize(pred).split(), _normalize(ref).split()
    if not p or not r:
        return 0.0
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def is_label(completion: str, labels=DBPEDIA_LABELS) -> bool:
    seg = (completion or "").strip().split("\n")[0]
    words = _normalize(seg).split()
    return bool(words) and words[0] in labels


def readout(ft, task: NewTask, cfg, with_text: bool = True, labels=DBPEDIA_LABELS) -> Dict:
    """Greedy recall + completions + gold log-prob + DBpedia-label rate."""
    from .codebook_memory import _mean_logliks
    comps, hits = [], []
    for prompt, _ in task.eval_examples:
        out = ft.generate(prompt, temperature=0.0, n=1,
                          max_new_tokens=cfg.open_max_new_tokens)
        c = out[0] if out else ""
        comps.append(c)
        hits.append(task.reward(prompt, c) > 0)
    lp = _mean_logliks(ft, [(p, " " + str(g)) for p, g in task.eval_examples],
                       cfg.seq_len, batch_size=8)
    res = {"greedy": float(np.mean(hits)), "per_item": [bool(h) for h in hits],
           "gold_logprob_mean": float(np.mean(lp)), "gold_logprob_per_item": lp,
           "label_rate": float(np.mean([is_label(c, labels) for c in comps]))}
    if with_text:
        res["completions"] = comps
    return res


def atomic_write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


# ------------------------------------------------------- restorer datasets
def nq_items(seed: int, n: int) -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/nq_open", split="validation")
    idx = list(range(len(ds)))
    random.Random(seed + 9101).shuffle(idx)
    out = []
    for i in idx:
        r = ds[i]
        ans = [a for a in r["answer"] if a.strip()]
        if ans and len(ans[0]) <= 40:
            q = r["question"].strip()
            q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
            out.append({"id": f"nq{i}", "question": q, "answers": ans})
        if len(out) >= n:
            break
    return out


def wikitext_task(seed: int, n: int) -> NewTask:
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    paras = [t.strip() for t in ds["text"]
             if len(t.strip()) > 400 and not t.strip().startswith("=")]
    random.Random(seed + 9202).shuffle(paras)
    sft = []
    for p in paras[:n]:
        words = p.split()
        sft.append((" ".join(words[:40]), " " + " ".join(words[40:80])))
    return NewTask(name="wikitext_restorer", sft_examples=sft,
                   rl_prompts=[a for a, _ in sft], reward=lambda p, c: 0.0,
                   eval_examples=sft[:8], metric="match")


# ------------------------------------------------------------ restorers
def _generative_cfg(task: str, steps: int, seed: int, lr, tag: str) -> ExperimentConfig:
    """Config that resolves to a saved run_generative() checkpoint and split."""
    over = {"seed": seed, "task": task, "n_train_steps": steps,
            "output_dir": str(OUT / "generative" / tag),
            "method_kwargs": {"cm_restudy_lr": 3.0e-4}}
    if lr is not None:
        over["lr"] = lr
        over["method_kwargs"]["cm_acquire_lr"] = 3.0e-4
    return load_cfg(HEADLINE_CFG, **over)


def run_restorers(seed: int, budgets: List[int], force: bool = False,
                  source: str | None = None, task: str = "alpaca", steps: int = 800,
                  lr=None) -> Dict:
    """source=None: headline DBpedia factorial. source=<tag>: a generative run
    (e.g. alpaca_s800_lr0.001_acqfix_full) with the same task/steps/lr."""
    if source:
        _register_generative()
        cfg = _generative_cfg(task, steps, seed, lr, source)
        out = OUT / f"restorers_{source}" / f"seed{seed}.json"
    else:
        cfg = load_cfg(HEADLINE_CFG, seed=seed)
        out = OUT / "restorers" / f"seed{seed}.json"
    if out.exists() and not force:
        return json.loads(out.read_text())
    return restorers_core(cfg, seed, budgets, out)


def restorers_core(cfg: ExperimentConfig, seed: int, budgets: List[int], out: Path,
                   labels=DBPEDIA_LABELS) -> Dict:
    """Restorer sweep from cfg's saved post-interference checkpoint (any model/tuning)."""
    from .realknow_memory import build_realknow_split
    t0 = time.time()
    _seed_everything(seed)
    base, ft, trainable, tok = build_models(cfg)
    from .realknow_memory import split_path
    sp = split_path(cfg)
    assert Path(sp).exists(), f"expected saved split {sp}"  # never rebuild a different split
    split = build_realknow_split(base, cfg, tok)
    A, B, C = split["acquired"], split["novice"], split["disjoint_known"]
    tA, tB, tC = (build_qa_task(f"rb_{n}", it) for n, it in (("A", A), ("B", B), ("C", C)))
    post_b = ckpt.ckpt_dir(cfg, "realknow_interaction_postB")
    assert ckpt.load_into(trainable, post_b), post_b
    res: Dict = {"seed": seed, "source_checkpoint": post_b,
                 "k0": {"A": readout(ft, tA, cfg, labels=labels), "B": readout(ft, tB, cfg, labels=labels),
                        "C": readout(ft, tC, cfg, labels=labels)}}
    logger.info("[restorers %d] k0 A=%.3f B=%.3f lpA=%.3f lpB=%.3f labelA=%.2f", seed,
                res["k0"]["A"]["greedy"], res["k0"]["B"]["greedy"],
                res["k0"]["A"]["gold_logprob_mean"], res["k0"]["B"]["gold_logprob_mean"],
                res["k0"]["A"]["label_rate"])
    n = len(C)
    nq = nq_items(seed, n)
    arms = {
        "C_true": tC,
        "nq_open": build_qa_task("rb_nq", nq),
        "const_answer": build_qa_task("rb_const", [
            {"id": f"{it['id']}__const", "question": it["question"], "answers": ["unknown"]}
            for it in C]),
        "wikitext": wikitext_task(seed, n),
    }
    nq_eval = build_qa_task("rb_nq_eval", nq)
    kw = cfg.method_kwargs or {}
    rcfg = dataclasses.replace(cfg, lr=float(kw["cm_restudy_lr"])) if kw.get("cm_restudy_lr") else cfg
    curve = []
    for arm, task in arms.items():
        for k in budgets:
            assert ckpt.load_into(trainable, post_b)
            tm = _train(trainable, tok, task, rcfg, k, seed + k)
            ra, rb = readout(ft, tA, cfg, False, labels), readout(ft, tB, cfg, False, labels)
            row = {"arm": arm, "k": k, "A": ra["greedy"], "B": rb["greedy"],
                   "gap": ra["greedy"] - rb["greedy"],
                   "lpA": ra["gold_logprob_mean"], "lpB": rb["gold_logprob_mean"],
                   "labelA": ra["label_rate"], "labelB": rb["label_rate"],
                   "A_per_item": ra["per_item"], "B_per_item": rb["per_item"],
                   "final_loss": tm.get("final_loss")}
            if arm != "wikitext":  # restorer's own access (paper: match on this)
                row["restorer_own_access"] = _eval_open(
                    ft, nq_eval if arm == "nq_open" else task, cfg)["greedy"]
            from .codebook_memory import _mean_logliks
            row["restorer_own_logprob"] = float(np.mean(_mean_logliks(
                ft, task.sft_examples[:64], cfg.seq_len, batch_size=8)))
            curve.append(row)
            logger.info("[restorers %d] %-12s k=%-3d A=%.3f B=%.3f gap=%+.3f", seed,
                        arm, k, row["A"], row["B"], row["gap"])
            atomic_write(out.with_suffix(".partial.json"), {**res, "restudy": curve})
    res.update(restudy=curve, nq_items=nq[:10], wall_time_sec=time.time() - t0,
               config=cfg.to_dict())
    atomic_write(out, res)
    return res


# ------------------------------------------------------------- zero-step
def run_zerostep(depths: List[int], seeds: List[int], force: bool = False) -> None:
    from .realknow_memory import build_realknow_split
    first = load_cfg(f"configs/innovation_interference/realknow_llama3b_interference_{depths[0]}.yaml",
                     seed=seeds[0])
    base, ft, trainable, tok = build_models(first)
    for d in depths:
        for s in seeds:
            out = OUT / "zerostep" / f"interference{d}_seed{s}.json"
            if out.exists() and not force:
                continue
            cfg = load_cfg(f"configs/innovation_interference/realknow_llama3b_interference_{d}.yaml", seed=s)
            split = build_realknow_split(base, cfg, tok)
            post_b = ckpt.ckpt_dir(cfg, "realknow_interaction_postB")
            assert ckpt.load_into(trainable, post_b), post_b
            r = {"depth": d, "seed": s, "source_checkpoint": post_b}
            for name, key in (("A", "acquired"), ("B", "novice"), ("C", "disjoint_known")):
                r[name] = readout(ft, build_qa_task(f"zs_{name}", split[key]), cfg)
            logger.info("[zerostep d=%d s=%d] A=%.3f lpA=%.3f lpB=%.3f labelA=%.2f", d, s,
                        r["A"]["greedy"], r["A"]["gold_logprob_mean"],
                        r["B"]["gold_logprob_mean"], r["A"]["label_rate"])
            atomic_write(out, r)


# -------------------------------------------------------- article split
def write_article_split(cfg: ExperimentConfig) -> None:
    from datasets import load_dataset
    from .realknow_memory import _base_greedy_flags, split_path
    sp = split_path(cfg)
    if sp.exists():
        return
    kw = cfg.method_kwargs or {}
    set_size, pool_size = int(kw.get("rk_set_size", 150)), int(kw.get("rk_pool_size", 2000))
    title = {r["id"]: r["title"] for r in load_dataset("rajpurkar/squad_v2", split="validation")}
    base, ft, trainable, tok = build_models(cfg)
    pool = load_realknow_pool(cfg.seed, pool_size)
    flags = _base_greedy_flags(base, pool, cfg)
    unknown = [it for it, f in zip(pool, flags) if not f]
    by_t: Dict[str, List] = {}
    for it in unknown:
        by_t.setdefault(title[str(it["id"])], []).append(it)
    titles = sorted(by_t)
    rng = random.Random(cfg.seed + 60606)
    rng.shuffle(titles)
    groups: List[List] = [[], [], []]
    gtitles: List[List[str]] = [[], [], []]
    for t in titles:  # balanced random assignment of whole articles
        g = min(range(3), key=lambda j: (len(groups[j]), rng.random()))
        groups[g] += by_t[t]
        gtitles[g].append(t)
    for g in groups:
        rng.shuffle(g)
        if len(g) < set_size:
            raise SystemExit(f"article split: group has {len(g)} < {set_size} unknown items")
    A, B, C = (g[:set_size] for g in groups)
    diag = {"design": "randomized_interaction", "split_by": "article",
            "pool_size": len(pool), "base_unknown": len(unknown),
            "titles": {"A": gtitles[0], "B": gtitles[1], "C": gtitles[2]}}
    atomic_write(sp, {"acquired_ids": [str(i["id"]) for i in A],
                      "novice_ids": [str(i["id"]) for i in B],
                      "disjoint_known_ids": [str(i["id"]) for i in C],
                      "novice_items": None, "diag": diag})
    del base, ft, trainable
    gc.collect()
    import torch
    torch.cuda.empty_cache()


def run_article(seed: int, force: bool = False) -> Dict:
    from .realknow_memory import run_realknow_interaction
    cfg = load_cfg(HEADLINE_CFG, seed=seed, output_dir=str(OUT / "article_split"))
    write_article_split(cfg)
    return run_realknow_interaction(cfg, force=force)


# ------------------------------------------------- generative interference
def _register_generative() -> None:
    if "alpaca" in TASKS._items:
        return
    from datasets import load_dataset

    def _mk(name, pairs, n, seed):
        rng = random.Random(seed)
        rng.shuffle(pairs)
        held, train = pairs[:128], pairs[128:128 + n]
        refs = dict(held)
        return NewTask(name=name, sft_examples=train,
                       rl_prompts=[p for p, _ in train],
                       reward=lambda p, c: _token_f1(c, " ".join(refs.get(p, "").split()[:32])),
                       eval_examples=held, metric="match")

    @TASKS.register("alpaca")
    def _alpaca(n: int, seed: int) -> NewTask:
        ds = load_dataset("tatsu-lab/alpaca", split="train")
        pairs = []
        for r in ds:
            if not r["output"].strip() or len(r["output"]) > 1200:
                continue
            inst = r["instruction"].strip() + ("\n" + r["input"].strip() if r["input"].strip() else "")
            pairs.append((f"### Instruction:\n{inst}\n\n### Response:", " " + r["output"].strip()))
        return _mk("alpaca", pairs, n, seed)

    @TASKS.register("yahoo_longform")
    def _yahoo(n: int, seed: int) -> NewTask:
        ds = load_dataset("yahoo_answers_topics", split="test")
        pairs = []
        for r in ds:
            a = (r["best_answer"] or "").strip()
            if len(a) < 40 or len(a) > 1200:
                continue
            q = (r["question_title"] + " " + (r["question_content"] or "")).strip()
            pairs.append((f"Question: {q}\nAnswer:", " " + a))
        return _mk("yahoo_longform", pairs, n, seed)


def run_generative(task: str, steps: int, seed: int, lr: float | None,
                   stop_after_b: bool, tag: str, force: bool = False) -> Dict:
    from .realknow_memory import run_realknow_interaction
    _register_generative()
    over = {"seed": seed, "task": task, "n_train_steps": steps,
            "output_dir": str(OUT / "generative" / tag),
            "method_kwargs": {"rk_stop_after_b": stop_after_b,
                              # restudy keeps the headline LR even if interference LR changes
                              "cm_restudy_lr": 3.0e-4}}
    if stop_after_b:
        over["method_kwargs"]["cm_post_b_samples"] = 1
    if lr is not None:
        over["lr"] = lr
        # only interference changes LR; acquisition stays at the headline LR
        over["method_kwargs"]["cm_acquire_lr"] = 3.0e-4
    cfg = load_cfg(HEADLINE_CFG, **over)
    return run_realknow_interaction(cfg, force=force)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["restorers", "zerostep", "article", "generative"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, nargs="*", default=[100, 101, 102, 103, 104])
    ap.add_argument("--depths", type=int, nargs="*", default=[100, 400, 800, 1200])
    ap.add_argument("--budgets", type=int, nargs="*", default=[2, 4, 8, 16, 32])
    ap.add_argument("--task", default="alpaca")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--stop-after-b", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--source", default=None, help="restorers: generative run tag")
    a = ap.parse_args()
    if a.mode == "restorers":
        run_restorers(a.seed, a.budgets, a.force, a.source, a.task, a.steps, a.lr)
    elif a.mode == "zerostep":
        run_zerostep(a.depths, a.seeds, a.force)
    elif a.mode == "article":
        run_article(a.seed, a.force)
    else:
        tag = a.tag or f"{a.task}_s{a.steps}_lr{a.lr or 'base'}{'_calib' if a.stop_after_b else ''}"
        run_generative(a.task, a.steps, a.seed, a.lr, a.stop_after_b, tag, a.force)


if __name__ == "__main__":
    main()
