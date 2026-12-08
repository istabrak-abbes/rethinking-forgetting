"""Counterfactual memory advantage: the three-branch go/no-go pilot.

Branches (identical base checkpoint, identical interference):
  acquired : train world A to criterion, then interfere with task B
  novice   : train a difficulty-matched DISJOINT world C (same size, same
             compute), then the same B — never sees any information about A
  exposure : train A's inputs with permuted labels (no information about the
             true mappings), then the same B

After B, every branch is evaluated on A's hidden tests (unseen paraphrase
templates + 2-hop compositions) under
  I0  elicitation: greedy + best-of-16 sampling (T=1)
  I1  cue: the same, with an unlabeled entity-list cue in the prompt — this is
      where oracle-verified best-of-N can "recover" a novice by guessing
  I3  restudy: fine-tune on k atomic examples, k in cf_budgets, optimizer
      reset each time, scoring HIDDEN tests only

Counterfactual savings = cost for the acquired branch to reach a target vs.
the novice branch, computed by the gate analysis over the branch JSONs.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .config import ExperimentConfig
from .data.tasks import load_task
from .pipeline import _eval_new_task, _seed_everything, build_models
from .synthworld import (comp_items, hidden_iid_items, make_verifier,
                         make_world, world_task)
from .training.base import METHODS

logger = logging.getLogger("recoverable_forgetting.counterfactual")

BRANCHES = ("acquired", "novice", "exposure")


def _eval_items(ft_w, items, cfg, n_best: int = 16, cue: str = "") -> Dict:
    """Greedy accuracy + best-of-n reach (T=1) over (prompt, gold) items."""
    greedy, reach, first_hit = [], [], []
    for prompt, gold in items:
        v = make_verifier(gold)
        g = ft_w.generate(cue + prompt, temperature=0.0, n=1,
                          max_new_tokens=cfg.open_max_new_tokens)
        greedy.append(bool(g) and v(g[0]) > 0)
        s = ft_w.generate(cue + prompt, temperature=1.0, n=n_best,
                          max_new_tokens=cfg.open_max_new_tokens, top_p=1.0)
        ok = [v(c) > 0 for c in s]
        reach.append(any(ok))
        first_hit.append(ok.index(True) + 1 if any(ok) else None)
    return {"greedy": float(np.mean(greedy)), "reach": float(np.mean(reach)),
            "n_best": n_best, "n": len(items),
            "first_hit_median": (float(np.median([h for h in first_hit if h]))
                                 if any(first_hit) else None)}


def _train(model, tok, task, cfg, steps: int, seed: int):
    sub = dataclasses.replace(cfg, n_train_steps=steps, seed=seed,
                              method="sft", method_kwargs={})
    trainer = METHODS.get("sft")(sub)
    return trainer.fit(model, tok, task)


def run_counterfactual(cfg: ExperimentConfig, branch: str, force: bool = False) -> Dict:
    assert branch in BRANCHES, branch
    out_path = (Path(cfg.output_dir) / "counterfactual"
                / f"{cfg.slug.replace('/', '__')}_{branch}.json")
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    t0 = time.time()
    _seed_everything(cfg.seed)
    kw = cfg.method_kwargs or {}
    a_steps = int(kw.get("cf_a_steps", 400))
    budgets = list(kw.get("cf_budgets", [1, 2, 4, 8, 16, 32, 64, 128]))
    restudy_epochs = int(kw.get("cf_restudy_epochs", 8))

    # World A is seed-fixed PER cfg.seed so branches of the same seed share it;
    # the novice's control world C is disjoint by a fixed offset.
    world_a = make_world(cfg.seed * 1000 + 1)
    world_c = make_world(cfg.seed * 1000 + 2)
    hidden_iid = hidden_iid_items(world_a)
    hidden_comp = comp_items(world_a)
    # unlabeled domain cue (I1): entity list only, no mappings
    cue = ("Known beings of " + world_a["name"] + ": "
           + ", ".join(world_a["entities"][:24]) + ".\n")

    task_a = world_task(world_a, seed=cfg.seed)
    phase1 = {"acquired": task_a,
              "novice": world_task(world_c, seed=cfg.seed),
              "exposure": world_task(world_a, permute_labels=True, seed=cfg.seed)}[branch]
    task_b = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)

    base_w, ft_w, trainable, tok = build_models(cfg)
    from . import checkpoint as ckpt
    res: Dict = {"config": cfg.to_dict(), "branch": branch,
                 "world_a": world_a["name"], "n_entities": len(world_a["entities"]),
                 "budgets": budgets, "a_steps": a_steps}

    # ---- phase 1: acquisition (or matched control) --------------------------
    tm1 = _train(trainable, tok, phase1, cfg, a_steps, cfg.seed)
    res["phase1_final_loss"] = tm1.get("final_loss")
    res["post_A"] = {"hidden_iid": _eval_items(ft_w, hidden_iid, cfg),
                     "hidden_comp": _eval_items(ft_w, hidden_comp, cfg)}
    logger.info("[%s] post-A hidden_iid greedy=%.3f comp greedy=%.3f", branch,
                res["post_A"]["hidden_iid"]["greedy"],
                res["post_A"]["hidden_comp"]["greedy"])

    # ---- phase 2: interference (identical across branches) ------------------
    tm2 = _train(trainable, tok, task_b, cfg, cfg.n_train_steps, cfg.seed)
    res["phase2_final_loss"] = tm2.get("final_loss")
    res["b_task_acc"] = _eval_new_task(ft_w, task_b, cfg)
    post_b_dir = ckpt.ckpt_dir(cfg, f"cf_{branch}_postB")
    ckpt.save(trainable, post_b_dir)
    res["post_B"] = {
        "hidden_iid": _eval_items(ft_w, hidden_iid, cfg),
        "hidden_comp": _eval_items(ft_w, hidden_comp, cfg),
        "hidden_iid_cued": _eval_items(ft_w, hidden_iid, cfg, cue=cue),
        "hidden_comp_cued": _eval_items(ft_w, hidden_comp, cfg, cue=cue),
    }
    logger.info("[%s] B acc=%.3f | post-B iid greedy=%.3f reach16=%.3f "
                "(cued reach16=%.3f)", branch, res["b_task_acc"],
                res["post_B"]["hidden_iid"]["greedy"],
                res["post_B"]["hidden_iid"]["reach"],
                res["post_B"]["hidden_iid_cued"]["reach"])

    # ---- phase 3: restudy sweep (I3), optimizer + weights reset per budget ---
    atomic = task_a.sft_examples          # TRUE examples for every branch
    rng = np.random.default_rng(cfg.seed)
    curve: List[Dict] = []
    for k in budgets:
        ckpt.load_into(trainable, post_b_dir)
        idx = rng.choice(len(atomic), size=min(k, len(atomic)), replace=False)
        sub = [atomic[i] for i in idx]
        steps = max(4, min(64, restudy_epochs * max(1, k // max(cfg.batch_size, 1))))
        sub_task = dataclasses.replace(task_a, sft_examples=sub)
        _train(trainable, tok, sub_task, cfg, steps, cfg.seed + k)
        row = {"k": int(k), "steps": steps,
               "hidden_iid": _eval_items(ft_w, hidden_iid, cfg, n_best=4),
               "hidden_comp": _eval_items(ft_w, hidden_comp, cfg, n_best=4)}
        curve.append(row)
        logger.info("[%s] restudy k=%-4d iid greedy=%.3f comp greedy=%.3f",
                    branch, k, row["hidden_iid"]["greedy"],
                    row["hidden_comp"]["greedy"])
    res["restudy"] = curve
    res["wall_time_sec"] = time.time() - t0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    logger.info("COUNTERFACTUAL %s done -> %s", branch, out_path)
    return res
