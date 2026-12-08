"""Counterfactual memory for a learned answer codebook.

This is the acquisition-valid replacement for the first synthetic-world pilot.
All branches learn the same DBpedia semantics on the same training texts, but
only ``acquired`` receives the target A..N codebook:

* acquired: class -> target code (A..N)
* novice: class -> a disjoint, token-length-matched codebook (O..Z, @, #)
* exposure: class -> a fixed derangement of the target codes

Evaluation uses disjoint texts.  It separately measures the learned target
binding (open generation) and the semantic decision (closed-set scoring over
natural class names).  After a shared interference task, every branch restudies
the target codebook with identical nested data subsets and fresh optimizers.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import ExperimentConfig
from .data.classification import _rows
from .data.tasks import NewTask, load_task
from .pipeline import _eval_new_task, _seed_everything, build_models
from .training.base import METHODS

logger = logging.getLogger("recoverable_forgetting.codebook_memory")

BRANCHES = ("acquired", "novice", "exposure", "naive")
TARGET_CODES = list("ABCDEFGHIJKLMN")
CONTROL_CODES = list("OPQRSTUVWXYZ") + ["@", "#"]


def code_verifier(correct: str, codes: Sequence[str]):
    """Return a boundary-aware verifier for short answer codes.

    The older recoding verifier used substring matching, which makes a code
    such as ``A`` spuriously match the letter *a* inside ordinary prose.  Here
    the earliest standalone code wins, case-insensitively.
    """

    pats = {
        c: re.compile(r"(?<![A-Za-z0-9_])" + re.escape(c) +
                      r"(?![A-Za-z0-9_])", re.IGNORECASE)
        for c in codes
    }
    correct_u = correct.upper()

    def _verify(completion: str) -> bool:
        text = (completion or "").strip()
        hits = []
        for code, pat in pats.items():
            match = pat.search(text)
            if match:
                hits.append((match.start(), code))
        return bool(hits) and min(hits)[1].upper() == correct_u

    return _verify


def _natural_verifier(correct: str, names: Sequence[str]):
    correct_l = correct.lower()

    def _verify(completion: str) -> bool:
        text = (completion or "").strip().lower()
        hits = [(text.find(n.lower()), n) for n in names if n.lower() in text]
        hits = [(pos, name) for pos, name in hits if pos >= 0]
        return bool(hits) and min(hits)[1].lower() == correct_l

    return _verify


def _code_prompt(text: str, codes: Sequence[str]) -> str:
    return ("Classify the following text. Return exactly one code from: "
            + ", ".join(codes) + ".\nText: " + text.strip()[:1200]
            + "\nCategory code:")


def _cued_code_prompt(text: str, names: Sequence[str], codes: Sequence[str]) -> str:
    mapping = "; ".join(f"{name}={code}" for name, code in zip(names, codes))
    return (f"Codebook: {mapping}.\nClassify the text using that codebook.\n"
            f"Text: {text.strip()[:1200]}\nCategory code:")


def _natural_prompt(text: str, names: Sequence[str]) -> str:
    return ("Classify the following text into one of these categories: "
            + ", ".join(names) + ".\nText: " + text.strip()[:1200]
            + "\nCategory:")


def _make_task(
    name: str,
    train_rows: Sequence[Tuple[str, int]],
    hidden_rows: Sequence[Tuple[str, int]],
    labels: Sequence[str],
    prompt_fn,
    verifier_fn,
) -> NewTask:
    train = [(prompt_fn(text), " " + labels[lab]) for text, lab in train_rows]
    evals = [(prompt_fn(text), labels[lab]) for text, lab in hidden_rows]
    gold = {p: g for p, g in train + evals}

    def reward(prompt: str, completion: str) -> float:
        answer = gold.get(prompt)
        return float(verifier_fn(answer)(completion)) if answer is not None else 0.0

    return NewTask(
        name=name,
        sft_examples=train,
        rl_prompts=[p for p, _ in train],
        reward=reward,
        eval_examples=evals,
        metric="match",
    )


def build_codebook_bundle(
    train_rows: Sequence[Tuple[str, int]],
    hidden_rows: Sequence[Tuple[str, int]],
    names: Sequence[str],
    swap_codes: bool = False,
) -> Dict[str, NewTask]:
    """Build target/control/deranged/natural tasks from an explicit split.

    ``swap_codes`` exchanges which isomorphic code set is the acquired *target*
    (default A..N) and which is the never-known *novice* (default O..Z,@,#). Run
    with the swap on for half the seeds so acquisition status is randomly assigned
    across the two isomorphic codebooks (a crossed design) -- this controls for
    one code set being intrinsically easier than the other, which a fixed
    assignment leaves open.
    """

    if len(names) != len(TARGET_CODES) or len(names) != len(CONTROL_CODES):
        raise ValueError("codebooks must match the number of semantic classes")
    tgt_codes = CONTROL_CODES if swap_codes else TARGET_CODES
    nov_codes = TARGET_CODES if swap_codes else CONTROL_CODES
    exposure_codes = tgt_codes[1:] + tgt_codes[:1]

    target = _make_task(
        "dbpedia_target_codebook", train_rows, hidden_rows, tgt_codes,
        lambda text: _code_prompt(text, tgt_codes),
        lambda answer: code_verifier(answer, tgt_codes),
    )
    novice = _make_task(
        "dbpedia_control_codebook", train_rows, hidden_rows, nov_codes,
        lambda text: _code_prompt(text, nov_codes),
        lambda answer: code_verifier(answer, nov_codes),
    )
    exposure = _make_task(
        "dbpedia_deranged_codebook", train_rows, hidden_rows, exposure_codes,
        lambda text: _code_prompt(text, tgt_codes),
        lambda answer: code_verifier(answer, tgt_codes),
    )
    cued = _make_task(
        "dbpedia_target_codebook_cued", [], hidden_rows, tgt_codes,
        lambda text: _cued_code_prompt(text, names, tgt_codes),
        lambda answer: code_verifier(answer, tgt_codes),
    )
    natural = _make_task(
        "dbpedia_natural", [], hidden_rows, names,
        lambda text: _natural_prompt(text, names),
        lambda answer: _natural_verifier(answer, names),
    )
    return {
        "target": target,
        "novice": novice,
        "exposure": exposure,
        "cued": cued,
        "natural": natural,
    }


def load_codebook_bundle(n_train: int, n_hidden: int, seed: int,
                         swap_codes: bool = False) -> Dict[str, NewTask]:
    rows, names = _rows("dbpedia", n_train + n_hidden, seed)
    if rows is None:
        raise SystemExit("dbpedia must be available for the codebook-memory experiment")
    if len(rows) < n_train + n_hidden:
        raise SystemExit("not enough DBpedia rows for the declared disjoint split")
    train_rows = rows[:n_train]
    hidden_rows = rows[n_train:n_train + n_hidden]
    return build_codebook_bundle(train_rows, hidden_rows, names, swap_codes=swap_codes)


def _eval_open(model, task: NewTask, cfg: ExperimentConfig, n_best: int = 1) -> Dict:
    greedy, reach = [], []
    for prompt, _ in task.eval_examples:
        out = model.generate(prompt, temperature=0.0, n=1,
                             max_new_tokens=cfg.open_max_new_tokens)
        greedy.append(bool(out) and task.reward(prompt, out[0]) > 0)
        if n_best > 1:
            samples = model.generate(prompt, temperature=1.0, n=n_best,
                                     max_new_tokens=cfg.open_max_new_tokens,
                                     top_p=1.0)
            reach.append(any(task.reward(prompt, sample) > 0 for sample in samples))
    result = {"greedy": float(np.mean(greedy)), "n": len(greedy),
              "per_item": [bool(g) for g in greedy]}
    if reach:
        result.update(reach=float(np.mean(reach)), n_best=n_best)
    return result


def _mean_logliks(model, pairs: Sequence[Tuple[str, str]], seq_len: int,
                  batch_size: int = 8) -> List[float]:
    """Batched mean token log-likelihoods for prompt/continuation pairs."""

    import torch

    tokenizer = model.tokenizer
    raw_model = model.model
    device = next(raw_model.parameters()).device
    pad = tokenizer.pad_token_id
    scores: List[float] = []
    was_training = raw_model.training
    raw_model.eval()
    ctx = model._ctx if hasattr(model, "_ctx") else nullcontext

    for start in range(0, len(pairs), batch_size):
        encoded = []
        for prompt, continuation in pairs[start:start + batch_size]:
            pids = tokenizer(prompt, add_special_tokens=True).input_ids
            cids = tokenizer(continuation, add_special_tokens=False).input_ids
            ids = (pids + cids)[:seq_len]
            labels = ([-100] * len(pids) + cids)[:seq_len]
            encoded.append((ids, labels))
        width = max(len(ids) for ids, _ in encoded)
        input_ids = torch.tensor(
            [ids + [pad] * (width - len(ids)) for ids, _ in encoded], device=device)
        labels = torch.tensor(
            [lab + [-100] * (width - len(lab)) for _, lab in encoded], device=device)
        attention = (input_ids != pad).long()
        with ctx(), torch.no_grad():
            logits = raw_model(input_ids=input_ids, attention_mask=attention).logits
        shifted = logits[:, :-1]
        targets = labels[:, 1:]
        for row in range(len(encoded)):
            keep = targets[row] != -100
            token_logits = shifted[row, keep].float()
            token_targets = targets[row, keep]
            if token_targets.numel() == 0:
                scores.append(float("-inf"))
                continue
            gold = token_logits.gather(1, token_targets[:, None]).squeeze(1)
            logp = gold - torch.logsumexp(token_logits, dim=-1)
            scores.append(float(logp.mean().cpu()))
        del logits, shifted, input_ids, labels, attention
    if was_training:
        raw_model.train()
    return scores


def _eval_semantic_closed(model, natural_task: NewTask, names: Sequence[str],
                          cfg: ExperimentConfig, n_items: int) -> Dict:
    evals = natural_task.eval_examples[:n_items]
    pairs = [(prompt, " " + name) for prompt, _ in evals for name in names]
    scores = _mean_logliks(model, pairs, cfg.seq_len,
                           batch_size=max(1, min(cfg.gen_batch_size, 8)))
    predictions = [int(np.argmax(scores[i:i + len(names)]))
                   for i in range(0, len(scores), len(names))]
    gold = [names.index(answer) for _, answer in evals]
    return {"closed_accuracy": float(np.mean(np.equal(predictions, gold))),
            "n": len(gold)}


def _train(model, tokenizer, task: NewTask, cfg: ExperimentConfig,
           steps: int, seed: int, method: str = "sft",
           method_kwargs: Dict | None = None) -> Dict:
    sub = dataclasses.replace(cfg, n_train_steps=steps, seed=seed,
                              method=method, method_kwargs=method_kwargs or {})
    return METHODS.get(method)(sub).fit(model, tokenizer, task)


def result_path(cfg: ExperimentConfig, branch: str) -> Path:
    model = cfg.model_name.split("/")[-1].lower()
    return (Path(cfg.output_dir) / "codebook_memory" /
            f"{model}__dbpedia_to_{cfg.task}_{branch}_seed{cfg.seed}.json")


def run_codebook_memory(cfg: ExperimentConfig, branch: str,
                        force: bool = False) -> Dict:
    if branch not in BRANCHES:
        raise ValueError(branch)
    out_path = result_path(cfg, branch)
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    t0 = time.time()
    _seed_everything(cfg.seed)
    kw = cfg.method_kwargs or {}
    n_train = int(kw.get("cm_train_examples", cfg.n_train_examples))
    n_hidden = int(kw.get("cm_hidden_examples", 256))
    semantic_n = min(int(kw.get("cm_semantic_examples", 64)), n_hidden)
    a_steps = int(kw.get("cm_a_steps", 600))
    stop_after_a = bool(kw.get("cm_stop_after_a", False))
    min_acquisition = float(kw.get("cm_min_acquisition", 0.85))
    post_b_samples = int(kw.get("cm_post_b_samples", 16))
    budgets = [int(k) for k in kw.get("cm_restudy_budgets", [1, 4, 16, 64, 128])]
    restudy_epochs = int(kw.get("cm_restudy_epochs", 8))
    max_restudy_steps = int(kw.get("cm_restudy_max_steps", 128))
    # Interference (phase B) method: "sft" (default, the eviction-prone update)
    # or "grpo" (the on-policy update predicted to preserve support). Phase-A
    # acquisition and the restudy recovery operator always stay SFT so the only
    # thing that varies across arms is the *interference* geometry.
    b_method = str(kw.get("cm_b_method", "sft"))
    b_method_kwargs = dict(kw.get("cm_b_method_kwargs", {}))

    # cm_swap_codes: exchange the acquired/novice code sets (crossed design).
    # "auto" swaps on odd seeds so both isomorphic codebooks serve as acquired
    # across seeds, controlling for one code set being intrinsically easier.
    _sw = kw.get("cm_swap_codes", False)
    swap_codes = (cfg.seed % 2 == 1) if _sw == "auto" else bool(_sw)
    bundle = load_codebook_bundle(n_train, n_hidden, cfg.seed, swap_codes=swap_codes)
    result_swap = swap_codes
    # "naive" is the neutral-prior control: it learns NO codebook in phase A, so
    # at restudy it carries neither the target trace (acquired) nor a competing
    # isomorphic code (novice). acquired-vs-naive isolates the retained target
    # trace; novice-vs-naive isolates the proactive-interference penalty of a
    # competing code -- together bounding the confound in the acquired/novice gap.
    is_naive = branch == "naive"
    phase1 = bundle["target"] if is_naive else \
        bundle[branch if branch != "acquired" else "target"]
    # Recover the fixed label vocabulary; the first hidden examples need not
    # happen to cover all fourteen classes.
    _, dbpedia_names = _rows("dbpedia", 1, cfg.seed)
    names = dbpedia_names
    base, ft, trainable, tokenizer = build_models(cfg)

    result: Dict = {
        "config": cfg.to_dict(),
        "branch": branch,
        "b_method": b_method,
        "swap_codes": result_swap,
        "target_codes": TARGET_CODES,
        "control_codes": CONTROL_CODES,
        "split": {"train": n_train, "hidden": n_hidden,
                  "semantic_hidden": semantic_n},
        "base": {
            "target_code": _eval_open(base, bundle["target"], cfg),
            "semantic": _eval_semantic_closed(base, bundle["natural"], names,
                                               cfg, semantic_n),
        },
    }

    if is_naive:
        own_code = _eval_open(ft, bundle["target"], cfg)   # no phase-A training
        target_code = own_code
        result["phase1_final_loss"] = None
    else:
        tm1 = _train(trainable, tokenizer, phase1, cfg, a_steps, cfg.seed)
        own_code = _eval_open(ft, phase1, cfg)
        target_code = own_code if branch == "acquired" else \
            _eval_open(ft, bundle["target"], cfg)
        result["phase1_final_loss"] = tm1.get("final_loss")
    result["post_A"] = {
        "own_code": own_code,
        "target_code": target_code,
        "semantic": _eval_semantic_closed(ft, bundle["natural"], names,
                                           cfg, semantic_n),
    }
    logger.info("[%s] post-A own-code=%.3f target-code=%.3f semantic=%.3f",
                branch, own_code["greedy"], target_code["greedy"],
                result["post_A"]["semantic"]["closed_accuracy"])

    if stop_after_a:
        result["status"] = "acquisition_only"
        result["wall_time_sec"] = time.time() - t0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        return result
    if not is_naive and own_code["greedy"] < min_acquisition:
        raise SystemExit(
            f"invalid phase-A acquisition for {branch}: {own_code['greedy']:.3f} "
            f"< {min_acquisition:.3f}"
        )

    task_b = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    b_target = kw.get("cm_b_target_acc")
    if b_target is not None:
        # Accuracy-calipered interference: train phase B in chunks and stop at
        # the first checkpoint reaching the target B-accuracy, so every branch
        # lands at matched interference difficulty (collapses the gate's
        # b_spread criterion by construction). Weights accumulate across chunks
        # (same model); only the optimizer resets per chunk, identically for
        # all branches, so the comparison stays fair.
        b_target = float(b_target)
        chunk = int(kw.get("cm_b_eval_every", 150))
        b_max = int(kw.get("cm_b_max_steps", cfg.n_train_steps))
        done, b_acc, final_loss = 0, 0.0, None
        while done < b_max:
            step = min(chunk, b_max - done)
            tm2 = _train(trainable, tokenizer, task_b, cfg, step, cfg.seed + done,
                         method=b_method, method_kwargs=b_method_kwargs)
            final_loss = tm2.get("final_loss")
            done += step
            b_acc = _eval_new_task(ft, task_b, cfg)
            logger.info("[%s] interference step=%d b_acc=%.3f (target %.2f)",
                        branch, done, b_acc, b_target)
            if b_acc >= b_target:
                break
        result["phase2_final_loss"] = final_loss
        result["b_steps"] = done
        result["b_task_acc"] = b_acc
    else:
        tm2 = _train(trainable, tokenizer, task_b, cfg, cfg.n_train_steps, cfg.seed,
                     method=b_method, method_kwargs=b_method_kwargs)
        result["phase2_final_loss"] = tm2.get("final_loss")
        result["b_task_acc"] = _eval_new_task(ft, task_b, cfg)
    result["post_B"] = {
        "target_code": _eval_open(ft, bundle["target"], cfg,
                                  n_best=post_b_samples),
        "target_code_cued": _eval_open(ft, bundle["cued"], cfg),
        "semantic": _eval_semantic_closed(ft, bundle["natural"], names,
                                           cfg, semantic_n),
    }
    logger.info("[%s] B=%.3f post-B target=%.3f reach%d=%.3f cue=%.3f semantic=%.3f",
                branch, result["b_task_acc"],
                result["post_B"]["target_code"]["greedy"], post_b_samples,
                result["post_B"]["target_code"].get("reach", float("nan")),
                result["post_B"]["target_code_cued"]["greedy"],
                result["post_B"]["semantic"]["closed_accuracy"])

    # Eviction-depth probe: stop after interference to read code_drop without
    # paying for the restudy recovery curve. Used to find an interference recipe
    # that actually evicts the acquired codebook (code_drop >= target) before
    # committing the full acquired/novice/exposure grid.
    if bool(kw.get("cm_stop_after_b", False)):
        result["code_drop"] = (result["post_A"]["target_code"]["greedy"]
                               - result["post_B"]["target_code"]["greedy"])
        result["status"] = "interference_only"
        result["wall_time_sec"] = time.time() - t0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        logger.info("[%s] stop_after_b: code_drop=%.3f", branch, result["code_drop"])
        return result

    from . import checkpoint as ckpt
    post_b_dir = ckpt.ckpt_dir(cfg, f"codebook_{branch}_postB")
    ckpt.save(trainable, post_b_dir)

    # Nested data subsets make every k-comparison paired across budgets and
    # branches. Optimizer state and model weights are reset for every budget.
    rng = np.random.default_rng(cfg.seed + 1701)
    order = rng.permutation(len(bundle["target"].sft_examples)).tolist()
    curve = []
    for k in budgets:
        ckpt.load_into(trainable, post_b_dir)
        subset = [bundle["target"].sft_examples[i]
                  for i in order[:min(k, len(order))]]
        steps = max(4, min(max_restudy_steps,
                           restudy_epochs * math.ceil(len(subset) / cfg.batch_size)))
        restudy_task = dataclasses.replace(bundle["target"], sft_examples=subset)
        _train(trainable, tokenizer, restudy_task, cfg, steps, cfg.seed + k)
        score = _eval_open(ft, bundle["target"], cfg)
        curve.append({"k": k, "steps": steps, "target_code": score})
        logger.info("[%s] restudy k=%d steps=%d hidden target=%.3f",
                    branch, k, steps, score["greedy"])
    result["restudy"] = curve
    result["wall_time_sec"] = time.time() - t0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("CODEBOOK MEMORY %s done -> %s", branch, out_path)
    return result
