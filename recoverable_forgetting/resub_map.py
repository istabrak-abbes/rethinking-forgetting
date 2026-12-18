"""Resubmission map: which kind of forgetting does each post-training method cause?

Plan + pre-registered rules: research-evaluations/resubmission-plan-2026-11-27.md

Each *cell* = (model, tuning, interference method/task).  Per cell:
  calib  : interference-only runs over a small grid (dev seeds 80, 81)
  gate   : pick the condition by the frozen rule -> <cell>/chosen.json
  full   : randomized factorial (acquire A u C, withhold B, interfere, direct and
           disjoint restudy k=2..256) on final seeds, at the chosen condition
  rest   : restorer sweep (true C, NQ, WikiText, constant answer) + k=0 readout

Usage:
  python -m recoverable_forgetting.resub_map list
  python -m recoverable_forgetting.resub_map calib --cell C --cond I --seed S
  python -m recoverable_forgetting.resub_map gate  --cell C
  python -m recoverable_forgetting.resub_map full  --cell C --seed S
  python -m recoverable_forgetting.resub_map rest  --cell C --seed S
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
from pathlib import Path
from typing import Dict, List

import numpy as np

from .data.tasks import TASKS, NewTask
from .data.realknow import _normalize
from .rebuttal_exps import (DBPEDIA_LABELS, _register_generative, _token_f1, atomic_write,
                            load_cfg, restorers_core)

logger = logging.getLogger("recoverable_forgetting.resub_map")
ROOT = Path("results/recoverable_forgetting")
OUT = ROOT / "resub_map"
SPLITS = OUT / "_splits"
DEV_SEEDS = [80, 81]
FINAL_SEEDS = [42, 43, 44, 46, 47]
AG_LABELS = {"world", "sports", "business", "technology"}
LLAMA = "configs/realknow_llama3b_interaction.yaml"
QWEN = "configs/realknow_qwen1p7b_interaction.yaml"


# ------------------------------------------------------------------ tasks
class PrefTask(NewTask):
    pass


def _register_resub_tasks() -> None:
    _register_generative()
    if "mbpp_code" in TASKS._items:
        return
    from datasets import load_dataset

    def _mk(name, pairs, n, seed, ref_words=32, cls=NewTask, extra=None):
        rng = random.Random(seed)
        rng.shuffle(pairs)
        held, train = pairs[:128], pairs[128:128 + n]
        refs = {p: c for p, c in held}
        t = cls(name=name, sft_examples=[(p, c) for p, c in train],
                rl_prompts=[p for p, _ in train],
                reward=lambda p, c: _token_f1(c, " ".join(refs.get(p, "").split()[:ref_words])),
                eval_examples=held, metric="match")
        if extra:
            for k, v in extra.items():
                setattr(t, k, v)
        return t

    @TASKS.register("mbpp_code")
    def _mbpp(n: int, seed: int) -> NewTask:
        ds = load_dataset("evalplus/mbppplus", split="test")
        pairs = [(f"### Task:\n{r['prompt'].strip()}\n\n### Python code:", "\n" + r["code"].strip())
                 for r in ds]
        rng = random.Random(seed); rng.shuffle(pairs)
        held, train = pairs[:64], pairs[64:]
        refs = dict(held)
        return NewTask(name="mbpp_code", sft_examples=train, rl_prompts=[p for p, _ in train],
                       reward=lambda p, c: _token_f1(c, " ".join(refs.get(p, "").split()[:64])),
                       eval_examples=held, metric="match")

    @TASKS.register("yahoo_lm")
    def _yahoo_lm(n: int, seed: int) -> NewTask:
        """Continued pretraining: plain next-token LM on community-QA prose
        (question + best answer as one document; no QA prompt format)."""
        ds = load_dataset("yahoo_answers_topics", split="test")
        pairs = []
        for r in ds:
            doc = " ".join(x.strip() for x in (r["question_title"], r["question_content"] or "",
                                               r["best_answer"] or "") if x and x.strip())
            w = doc.split()
            if len(w) < 60:
                continue
            pairs.append((" ".join(w[:16]), " " + " ".join(w[16:256])))
        return _mk("yahoo_lm", pairs, n, seed)

    @TASKS.register("ultrafeedback_dpo")
    def _uf(n: int, seed: int) -> NewTask:
        ds = load_dataset("trl-lib/ultrafeedback_binarized", split="train")
        rows = []
        for r in ds:
            if r["score_chosen"] <= r["score_rejected"]:
                continue
            p = r["chosen"][0]["content"].strip()
            c, j = r["chosen"][-1]["content"].strip(), r["rejected"][-1]["content"].strip()
            if not c or not j or len(p) > 1500 or c == j:
                continue
            rows.append((f"### Instruction:\n{p}\n\n### Response:", " " + c[:1500], " " + j[:1500]))
        rng = random.Random(seed); rng.shuffle(rows)
        held, train = rows[:128], rows[128:128 + n]
        refs = {p: c for p, c, _ in held}
        t = PrefTask(name="ultrafeedback_dpo", sft_examples=[(p, c) for p, c, _ in train],
                     rl_prompts=[p for p, _, _ in train],
                     reward=lambda p, c: _token_f1(c, " ".join(refs.get(p, "").split()[:32])),
                     eval_examples=[(p, c) for p, c, _ in held], metric="match")
        t.pref_examples = train
        return t


# ------------------------------------------------------------------ cells
def _grid(lrs, steps, kw=None, lr_in_kwargs=False):
    out = []
    for st in steps:
        for lr in lrs:
            c = {"steps": st, "lr": lr, "b_kwargs": dict(kw or {})}
            if lr_in_kwargs:
                c["b_kwargs"]["lr"] = lr
            out.append(c)
    return out


_GEN = _grid([3e-4, 5e-4, 1e-3], [800, 1600])
CELLS: Dict[str, Dict] = {
    # existing (7 seeds each, results under rebuttal_20261110) -- not re-run
    "llama3b_lora_dbpedia": {"existing": True},
    "llama3b_lora_alpaca": {"existing": True},
    # new
    "llama3b_lora_agnews": dict(base=LLAMA, task="ag_news", method="sft",
                                grid=_grid([3e-4], [400, 800, 1600]), labels=AG_LABELS),
    "llama3b_lora_gsm8k": dict(base=LLAMA, task="gsm8k", method="sft", grid=_GEN, max_new_tokens=320),
    "llama3b_lora_mbpp": dict(base=LLAMA, task="mbpp_code", method="sft", grid=_GEN, max_new_tokens=128),
    "llama3b_lora_cpt": dict(base=LLAMA, task="yahoo_lm", method="sft", grid=_GEN),
    "llama3b_lora_dpo": dict(base=LLAMA, task="ultrafeedback_dpo", method="dpo",
                             grid=_grid([1e-4, 3e-4, 1e-3], [800, 1600], {"dpo_beta": 0.1})),
    "llama3b_lora_grpo": dict(base=LLAMA, task="gsm8k", method="grpo",
                              grid=_grid([1e-5, 4e-5, 1e-4], [200, 400],
                                         {"group_size": 8, "rl_max_new_tokens": 192,
                                          "pg_micro_batch": 4}, lr_in_kwargs=True),
                              max_new_tokens=320),
    "llama3b_full_dbpedia": dict(base=LLAMA, task="dbpedia", method="sft", full=True,
                                 grid=_grid([5e-5, 1e-4], [400, 800]), labels=DBPEDIA_LABELS),
    "llama3b_full_alpaca": dict(base=LLAMA, task="alpaca", method="sft", full=True,
                                grid=_grid([5e-5, 1e-4, 2e-4], [800, 1600])),
    "qwen4b_lora_dbpedia": dict(base=QWEN, model="Qwen/Qwen3-4B", task="dbpedia", method="sft",
                                grid=_grid([3e-4], [400, 800]), labels=DBPEDIA_LABELS),
    "qwen4b_lora_alpaca": dict(base=QWEN, model="Qwen/Qwen3-4B", task="alpaca", method="sft",
                               grid=_GEN),
}
# Dose sweep requested by the review (fixed doses, not gated): same method, varying steps.
for _st in (100, 200, 400, 1600):
    CELLS[f"dose_alp_s{_st}"] = dict(base=LLAMA, task="alpaca", method="sft", grid=_grid([1e-3], [_st]), dose=True)
for _st in (100, 200, 800, 1600):
    CELLS[f"dose_fdbp_s{_st}"] = dict(base=LLAMA, task="dbpedia", method="sft", full=True,
                                       grid=_grid([1e-4], [_st]), labels=DBPEDIA_LABELS, dose=True)
# Panel review (2026-12-14): is "method" more than severity?  LoRA DBpedia dose sweep at the
# headline LR (longer doses than the gated 400) and at the Alpaca LR (1e-3, matched to dose_alp).
for _st in (800, 1600, 3200):
    CELLS[f"dose_dbp_s{_st}"] = dict(base=LLAMA, task="dbpedia", method="sft",
                                      grid=_grid([3e-4], [_st]), labels=DBPEDIA_LABELS, dose=True)
for _st in (100, 200, 400, 800, 1600):
    CELLS[f"dose_dbphi_s{_st}"] = dict(base=LLAMA, task="dbpedia", method="sft",
                                        grid=_grid([1e-3], [_st]), labels=DBPEDIA_LABELS, dose=True)
# External reviews (2026-12-17): gentler LoRA instruction tuning at the standard learning rate, fixed, not gated.
for _st in (1600, 3200):
    CELLS[f"alp_gentle_s{_st}"] = dict(base=LLAMA, task="alpaca", method="sft", grid=_grid([3e-4], [_st]), dose=True)
# 8B rows: the 3B map recipes transferred unchanged (fixed, not re-gated).
CELLS["llama8b_lora_dbpedia"] = dict(base=LLAMA, model="meta-llama/Llama-3.1-8B", task="dbpedia", method="sft",
                                     grid=_grid([3e-4], [400]), labels=DBPEDIA_LABELS, dose=True)
CELLS["llama8b_lora_alpaca"] = dict(base=LLAMA, model="meta-llama/Llama-3.1-8B", task="alpaca", method="sft",
                                    grid=_grid([1e-3], [800]), dose=True)
FULL_LR = 5e-5      # full-FT acquisition/restudy LR (as in the full-parameter study)
LORA_LR = 3e-4      # LoRA acquisition/restudy LR (headline)


def cell_cfg(cell: str, seed: int, cond: Dict, stage: str):
    spec = CELLS[cell]
    full = bool(spec.get("full"))
    base_lr = FULL_LR if full else LORA_LR
    mk = {"cm_acquire_lr": base_lr, "cm_restudy_lr": base_lr,
          "cm_b_method": spec["method"], "cm_b_method_kwargs": dict(cond.get("b_kwargs", {}))}
    if stage == "calib":
        mk.update(rk_stop_after_b=True, cm_post_b_samples=1)
    tag = f"{cell}/{stage}" + (f"_s{cond['steps']}_lr{cond['lr']:g}" if stage == "calib" else "")
    over = {"seed": seed, "task": spec["task"], "n_train_steps": cond["steps"],
            "lr": cond["lr"], "output_dir": str(OUT / tag), "method_kwargs": mk}
    if spec.get("model"):
        over["model_name"] = spec["model"]
    if spec.get("max_new_tokens"):      # interfering-task utility eval only (QA uses 16)
        over["max_new_tokens"] = spec["max_new_tokens"]
    if full:
        over.update(finetune_mode="full", gradient_checkpointing=True)
    return load_cfg(spec["base"], **over)


def _with_split_cache(cfg, fn):
    """Base-unknown screening is per (model, seed) and costs ~25 min: share it."""
    from .realknow_memory import split_path
    sp = split_path(cfg)
    cached = SPLITS / sp.name
    if cached.exists() and not sp.exists():
        sp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(cached, sp)
    res = fn()
    if sp.exists() and not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".tmp"); shutil.copy(sp, tmp); tmp.replace(cached)
    return res


def run_calib(cell: str, cond_i: int, seed: int, force=False):
    from .realknow_memory import run_realknow_interaction
    _register_resub_tasks()
    cfg = cell_cfg(cell, seed, CELLS[cell]["grid"][cond_i], "calib")
    return _with_split_cache(cfg, lambda: run_realknow_interaction(cfg, force=force))


def chosen(cell: str) -> Dict:
    return json.loads((OUT / cell / "chosen.json").read_text())


def run_full(cell: str, seed: int, force=False):
    from .realknow_memory import run_realknow_interaction
    _register_resub_tasks()
    cfg = cell_cfg(cell, seed, chosen(cell)["cond"], "full")
    return _with_split_cache(cfg, lambda: run_realknow_interaction(cfg, force=force))


def run_rest(cell: str, seed: int, force=False):
    _register_resub_tasks()
    cfg = cell_cfg(cell, seed, chosen(cell)["cond"], "full")
    out = OUT / cell / "restorers" / f"seed{seed}.json"
    if out.exists() and not force:
        return json.loads(out.read_text())
    labels = CELLS[cell].get("labels", set())
    return _with_split_cache(cfg, lambda: restorers_core(cfg, seed, [2, 4, 8, 16, 32, 64], out, labels))


# ------------------------------------------------------------------ gate
def gate(cell: str) -> Dict:
    """Frozen rule (plan section 3 + amendment 2026-11-27):
    pass = post-A A >= 0.8 and post-B A <= 0.10 on both dev seeds, and interfering-task
    utility >= 50% of the reference condition (fewest steps, lowest LR).
    Choose the passing condition with fewest steps, then lowest LR.
    If none passes: the most severe (lowest mean post-B A) non-degenerate condition with
    post-A >= 0.8, labelled 'partial'."""
    spec = CELLS[cell]
    rows = []
    for i, cond in enumerate(spec["grid"]):
        r = {"i": i, "cond": cond, "seeds": {}}
        for s in DEV_SEEDS:
            p = (Path(cell_cfg(cell, s, cond, "calib").output_dir) / "realknow_interaction")
            f = list(p.glob(f"*seed{s}.json"))
            if f:
                d = json.loads(f[0].read_text())
                r["seeds"][s] = dict(postA=d["post_A"]["acquired_A"]["greedy"],
                                     postB=d["post_B"]["acquired_A"]["greedy"], util=d["b_task_acc"])
        rows.append(r)
    done = [r for r in rows if len(r["seeds"]) == len(DEV_SEEDS)]
    if len(done) < len(rows):
        return {"cell": cell, "status": "incomplete", "done": len(done), "total": len(rows)}
    ref = min(rows, key=lambda r: (r["cond"]["steps"], r["cond"]["lr"]))
    ref_util = np.mean([v["util"] for v in ref["seeds"].values()])
    for r in rows:
        v = list(r["seeds"].values())
        r["acq_ok"] = bool(all(x["postA"] >= 0.8 for x in v))
        r["severe"] = bool(all(x["postB"] <= 0.10 for x in v))
        r["util_ok"] = bool(np.mean([x["util"] for x in v]) >= 0.5 * ref_util)
        r["mean_postB"] = float(np.mean([x["postB"] for x in v]))
    passing = [r for r in rows if r["acq_ok"] and r["severe"] and r["util_ok"]]
    if passing:
        pick, status = min(passing, key=lambda r: (r["cond"]["steps"], r["cond"]["lr"])), "severe"
    else:
        ok = [r for r in rows if r["acq_ok"] and r["util_ok"]]
        if not ok:
            res = {"cell": cell, "status": "no_valid_condition", "rows": rows}
            atomic_write(OUT / cell / "gate.json", res)
            return res
        pick, status = min(ok, key=lambda r: (r["mean_postB"], r["cond"]["steps"], r["cond"]["lr"])), "partial"
    res = {"cell": cell, "status": status, "cond": pick["cond"], "cond_index": pick["i"],
           "ref_util": float(ref_util), "rows": rows}
    atomic_write(OUT / cell / "gate.json", res)
    atomic_write(OUT / cell / "chosen.json", {"cond": pick["cond"], "status": status})
    return res


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["list", "calib", "gate", "full", "rest", "split"])
    ap.add_argument("--cell"); ap.add_argument("--cond", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.mode == "list":
        for c, s in CELLS.items():
            print(c, "existing" if s.get("existing") else f"{len(s['grid'])} conditions")
    elif a.mode == "calib":
        run_calib(a.cell, a.cond, a.seed, a.force)
    elif a.mode == "gate":
        print(json.dumps({k: v for k, v in gate(a.cell).items() if k != "rows"}, indent=1))
    elif a.mode == "full":
        run_full(a.cell, a.seed, a.force)
    elif a.mode == "rest":
        run_rest(a.cell, a.seed, a.force)
    elif a.mode == "split":   # precompute the base-unknown split only
        from .realknow_memory import build_realknow_split
        from .pipeline import build_models
        cfg = cell_cfg(a.cell, a.seed, CELLS[a.cell]["grid"][0], "calib")
        def _f():
            base, ft, tr, tok = build_models(cfg); build_realknow_split(base, cfg, tok)
        _with_split_cache(cfg, _f)


if __name__ == "__main__":
    main()
