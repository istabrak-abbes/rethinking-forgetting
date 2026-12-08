"""Counterfactual savings on REAL pretrained knowledge.

The real-knowledge sibling of ``facts_memory``. ``facts_memory`` measures
savings on FICTIONAL facts the model first learns in phase A; reviewers ask
whether the hero result holds on knowledge the base model ALREADY KNEW. Here
there is no phase-A training at all: the "acquired" set is real short-answer QA
the base already answers correctly, and the "novice" set is comparably-difficult
real QA the base does NOT answer, matched on a difficulty proxy.

The split is a read on the base model, computed at run time (needs a GPU forward
pass over the pool -- see ``build_realknow_split``):

  * acquired branch -> restudies items the base KNEW (recall ~high at baseline),
    which the shared interference then behaviorally evicts,
  * novice branch   -> restudies a matched set the base did NOT know (recall ~0
    at baseline, never evicted because never known).

Both branches skip phase A, share the identical phase-B interference (DBpedia
single-label classification -- the same task the permanent floor uses, cached as
``dbpedia``), then restudy THEIR OWN target set from the identical post-B
checkpoint under a nested restudy-steps grid with a fresh optimizer per budget.
Savings compares the cost for the base-known-then-evicted set to recover against
the cost for the base-unknown set to be learned from scratch.

The result JSON reuses the ``codebook_memory`` / ``facts_memory`` key NAMES
(``post_A.target_code.greedy`` = baseline recall of the branch's set,
``post_B.target_code`` with a best-of-N ``reach``, ``restudy[].k`` /
``restudy[].steps`` / ``restudy[].target_code.greedy``, ``b_task_acc``,
``code_drop``, ``branch``) so ``analysis/codebook_savings.py --subdir
realknow_memory`` reads it unchanged.
"""

from __future__ import annotations

import dataclasses
import difflib
import json
import logging
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .config import ExperimentConfig
from .data.realknow import (
    SYNTAX_PROMPT_FNS,
    alternate_qa_prompt,
    build_disjoint_restudy_task,
    build_prompted_qa_task,
    build_qa_task,
    load_realknow_pool,
    match_novice_by_score,
    match_novice_by_scramble,
    match_novice_to_acquired,
    qa_prompt,
)
from .data.realknow import answer_verifier as _answer_verifier
from .data.tasks import NewTask, load_task
from .facts_memory import _eval_open, _train
from .pipeline import _eval_new_task, _seed_everything, build_models

logger = logging.getLogger("recoverable_forgetting.realknow_memory")

BRANCHES = ("acquired", "novice")


def result_path(cfg: ExperimentConfig, branch: str) -> Path:
    model = cfg.model_name.split("/")[-1].lower()
    return (Path(cfg.output_dir) / "realknow_memory" /
            f"{model}__realknow_{branch}_seed{cfg.seed}.json")


def split_path(cfg: ExperimentConfig) -> Path:
    model = cfg.model_name.split("/")[-1].lower()
    return (Path(cfg.output_dir) / "realknow_memory" /
            f"{model}__realknow_split_seed{cfg.seed}.json")


def interaction_result_path(cfg: ExperimentConfig) -> Path:
    """One-file result for the acquisition x restudy factorial experiment."""
    model = cfg.model_name.split("/")[-1].lower()
    return (Path(cfg.output_dir) / "realknow_interaction" /
            f"{model}__realknow_interaction_seed{cfg.seed}.json")


def transfer_result_path(cfg: ExperimentConfig) -> Path:
    """One-file result for the acquired-vs-withheld restorer transfer test."""
    model = cfg.model_name.split("/")[-1].lower()
    return (Path(cfg.output_dir) / "realknow_transfer" /
            f"{model}__realknow_transfer_seed{cfg.seed}.json")


def syntax_result_path(cfg: ExperimentConfig) -> Path:
    """One-file result for the controlled answer-syntax/alignment sweep."""
    model = cfg.model_name.split("/")[-1].lower()
    return (Path(cfg.output_dir) / "realknow_syntax" /
            f"{model}__realknow_syntax_seed{cfg.seed}.json")


def normalized_token_edit_distance(left: List[int], right: List[int]) -> float:
    """Insertion/deletion/substitution distance, normalized by longer length."""
    if not left and not right:
        return 0.0
    prev = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        cur = [i]
        for j, b in enumerate(right, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1,
                           prev[j - 1] + int(a != b)))
        prev = cur
    return float(prev[-1]) / max(len(left), len(right), 1)


def _prompt_surface_metrics(tokenizer, items, prompt_fn) -> Dict[str, float]:
    """Average distance from the canonical interface with questions fixed."""
    edit, ratios = [], []
    for item in items:
        q = str(item["question"])
        canonical = qa_prompt(q)
        changed = prompt_fn(q)
        left = tokenizer(canonical, add_special_tokens=False).input_ids
        right = tokenizer(changed, add_special_tokens=False).input_ids
        edit.append(normalized_token_edit_distance(left, right))
        ratios.append(1.0 - difflib.SequenceMatcher(
            a=canonical, b=changed, autojunk=False).ratio())
    return {
        "mean_normalized_token_edit": float(np.mean(edit)),
        "mean_character_distance": float(np.mean(ratios)),
    }


def _mean_sft_gradient(trainable, tokenizer, task: NewTask,
                       cfg: ExperimentConfig, n: int):
    """Exact gradient of the prompt-masked SFT loss on a fixed small batch.

    The returned list follows trainable-parameter order. Keeping tensors split by
    parameter avoids constructing an additional full flattened LoRA vector.
    """
    import torch
    import torch.nn.functional as F

    from .training._batching import iter_sft_batches

    examples = list(task.sft_examples[:n])
    if not examples:
        raise ValueError(f"cannot measure a gradient for empty task {task.name}")
    params = [p for p in trainable.parameters() if p.requires_grad]
    device = next(trainable.parameters()).device
    batches = iter_sft_batches(examples, tokenizer, cfg.seq_len,
                               len(examples), device, seed=0)
    input_ids, labels, attn = next(batches)
    was_training = trainable.training
    trainable.train()
    logits = trainable(input_ids=input_ids, attention_mask=attn).logits
    loss = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)).float(),
        labels[:, 1:].reshape(-1), ignore_index=-100)
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    if not was_training:
        trainable.eval()
    vectors = [g.detach().clone() if g is not None else torch.zeros_like(p)
               for p, g in zip(params, grads)]
    return vectors, float(loss.detach())


def _gradient_cosine(left, right) -> float:
    """Exact cosine between two parameter-split gradient vectors."""
    import torch

    dot = torch.zeros((), device=left[0].device, dtype=torch.float64)
    l2 = torch.zeros_like(dot)
    r2 = torch.zeros_like(dot)
    for a, b in zip(left, right):
        af, bf = a.reshape(-1).double(), b.reshape(-1).double()
        dot += torch.dot(af, bf)
        l2 += torch.dot(af, af)
        r2 += torch.dot(bf, bf)
    denom = torch.sqrt(l2 * r2)
    return float(dot / denom) if float(denom) > 0 else float("nan")


def _base_greedy_flags(base, items, cfg: ExperimentConfig) -> List[bool]:
    """Per-item base greedy closed-book correctness (one GPU forward per item)."""
    flags: List[bool] = []
    for it in items:
        prompt = qa_prompt(str(it["question"]))
        out = base.generate(prompt, temperature=0.0, n=1,
                            max_new_tokens=cfg.open_max_new_tokens)
        flags.append(bool(out) and _answer_verifier(it["answers"])(out[0]))
    return flags


def _base_reliable_flags(base, items, cfg: ExperimentConfig,
                         n_samples: int, frac: float) -> List[bool]:
    """Reliability-gated base-known selection.

    A single greedy hit can be a lucky decode, especially on short answers. Here
    an item counts as base-known only if the base answers it correctly on the
    greedy decode AND on at least ``frac`` of ``n_samples`` stochastic draws
    (self-consistency), so the acquired set is stable prior knowledge rather than
    accidental successes. Addresses the ``1.00->0.01 is partly selection'' concern.
    """
    flags: List[bool] = []
    thresh = max(1, int(round(frac * n_samples)))
    for it in items:
        prompt = qa_prompt(str(it["question"]))
        verify = _answer_verifier(it["answers"])
        g = base.generate(prompt, temperature=0.0, n=1,
                          max_new_tokens=cfg.open_max_new_tokens)
        if not (g and verify(g[0])):
            flags.append(False)
            continue
        samples = base.generate(prompt, temperature=1.0, n=n_samples, top_p=1.0,
                                max_new_tokens=cfg.open_max_new_tokens)
        hits = sum(1 for s in samples if verify(s))
        flags.append(hits >= thresh)
    return flags


_PARAPHRASE_SHOTS = (
    ("What country is Normandy located in?", "In which country is Normandy found?"),
    ("Who designed the Eiffel Tower?", "The Eiffel Tower was designed by whom?"),
    ("When did the war end?", "In what year did the war come to an end?"),
)


def _paraphrase_questions(base, items, cfg: ExperimentConfig) -> List[str]:
    """Few-shot paraphrase of each item's question (same meaning, new surface).

    Uses the base model with a $3$-shot rewrite prompt; falls back to the original
    question if the rewrite is empty or degenerate (too short, or identical). The
    paraphrases are logged so their quality can be audited before interpreting the
    semantic-vs-surface result.
    """
    shots = "".join(f"Q: {a}\nRewrite: {b}\n\n" for a, b in _PARAPHRASE_SHOTS)
    out: List[str] = []
    for it in items:
        q = str(it["question"]).strip()
        prompt = f"{shots}Q: {q}\nRewrite:"
        gen = base.generate(prompt, temperature=0.0, n=1, max_new_tokens=40)
        para = (gen[0] if gen else "").strip().split("\n")[0].strip()
        # reject degenerate rewrites: empty, too short, or identical surface
        if len(para) < 8 or para.lower() == q.lower():
            para = q
        out.append(para)
    return out


def _base_answer_logprob(base, items, cfg: ExperimentConfig) -> List[float]:
    """Base-model unconditional mean answer log-prob (a learnability proxy).

    P(answer | neutral prefix) measures how easy the answer *string* is for the
    base to produce, decoupled from whether it knows the specific fact -- so
    base-known and base-unknown items overlap on it (unlike P(answer|question)),
    making it usable to difficulty-match the novice to the acquired set.
    """
    from .codebook_memory import _mean_logliks
    pairs = [("Answer:", " " + str(it["answers"][0])) for it in items]
    bs = max(1, min(cfg.gen_batch_size, 8))
    return _mean_logliks(base, pairs, cfg.seq_len, batch_size=bs)


def build_realknow_split(base, cfg: ExperimentConfig, tokenizer) -> Dict:
    """Split a real-QA pool into base-known / difficulty-matched base-unknown.

    Persisted to ``split_path`` (item ids + diagnostics) so both branches read
    the identical split and the GPU baseline pass runs once. Reloaded verbatim on
    later calls; recomputed (needs the base greedy pass) only when absent.
    """
    sp = split_path(cfg)
    kw = cfg.method_kwargs or {}
    pool_size = int(kw.get("rk_pool_size", 2000))
    set_size = int(kw.get("rk_set_size", 150))
    n_bins = int(kw.get("rk_difficulty_bins", 6))

    pool = load_realknow_pool(cfg.seed, pool_size)
    by_id = {str(it["id"]): it for it in pool}

    if sp.exists():
        saved = json.loads(sp.read_text())
        acquired = [by_id[i] for i in saved["acquired_ids"] if i in by_id]
        # scramble novices are synthetic (ids not in the pool), so their full
        # item dicts are persisted verbatim; otherwise reload by pool id.
        if saved.get("novice_items"):
            novice = list(saved["novice_items"])
        else:
            novice = [by_id[i] for i in saved["novice_ids"] if i in by_id]
        disjoint_known = [by_id[i] for i in saved.get("disjoint_known_ids", []) if i in by_id]
        logger.info("realknow split loaded (%d acquired / %d novice) <- %s",
                    len(acquired), len(novice), sp)
        return {"acquired": acquired, "novice": novice,
                "disjoint_known": disjoint_known, "diag": saved.get("diag", {})}

    # --- crux: base-known vs base-unknown by baseline correctness ---
    # rk_reliable_samples>0 upgrades the greedy split to a self-consistency one
    # (greedy hit + >=frac of N stochastic draws correct), so "base-known" is
    # stable prior knowledge, not a lucky decode.
    n_rel = int(kw.get("rk_reliable_samples", 0))
    if n_rel > 0:
        flags = _base_reliable_flags(base, pool, cfg, n_rel,
                                     float(kw.get("rk_reliable_frac", 0.8)))
    else:
        flags = _base_greedy_flags(base, pool, cfg)
    known = [it for it, f in zip(pool, flags) if f]
    unknown = [it for it, f in zip(pool, flags) if not f]
    rng = random.Random(cfg.seed + 31337)
    rng.shuffle(known)
    # rk_design="randomized": the clean causal counterfactual. Both sets are
    # drawn from base-UNKNOWN items and RANDOMLY assigned to acquired vs novice
    # (seed-dependent, so the assignment is crossed across seeds); the acquired
    # set is then trained in phase A (see run_realknow_memory). This removes the
    # base-correct-vs-incorrect confound entirely: acquisition history, not
    # baseline item identity, is the manipulated variable.
    design = str(kw.get("rk_design", "pretrained"))
    if design in {"randomized", "randomized_interaction"}:
        n_sets = 3 if design == "randomized_interaction" else 2
        if len(unknown) < n_sets * set_size:
            raise SystemExit(f"realknow {design}: need {n_sets*set_size} base-unknown, "
                             f"have {len(unknown)}; enlarge rk_pool_size.")
        rng2 = random.Random(cfg.seed + 20259)
        pool2 = list(unknown); rng2.shuffle(pool2)
        acquired = pool2[:set_size]; novice = pool2[set_size:2 * set_size]
        disjoint_known = (pool2[2 * set_size:3 * set_size]
                          if design == "randomized_interaction" else [])
        diag = {"design": design, "pool_size": len(pool),
                "base_unknown": len(unknown), "base_known_frac": float(len(known)/max(1,len(pool)))}
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps({
            "acquired_ids": [str(it["id"]) for it in acquired],
            "novice_ids": [str(it["id"]) for it in novice],
            # Historical key name: for the interaction design this is set C,
            # base-unknown initially and acquired alongside A in phase A.
            "disjoint_known_ids": [str(it["id"]) for it in disjoint_known],
            "novice_items": None, "diag": diag}, indent=2))
        logger.info("realknow %s split: %d A / %d B / %d C from base-unknown "
                    "(crossed by seed)", design, len(acquired), len(novice),
                    len(disjoint_known))
        return {"acquired": acquired, "novice": novice,
                "disjoint_known": disjoint_known, "diag": diag}

    if len(known) < set_size:
        raise SystemExit(
            f"realknow: base knows only {len(known)}/{len(pool)} pool items "
            f"(< requested acquired set_size={set_size}); enlarge rk_pool_size "
            "or lower rk_set_size."
        )

    acquired = known[:set_size]
    # a second, disjoint base-known set M'' (for the interface-vs-item control:
    # restudy M'' and read recall on M -- if M recovers from M'' restudy alone,
    # the savings is output-interface restoration, not an item-specific trace).
    disjoint_known = known[set_size:2 * set_size]
    match_mode = str(kw.get("rk_match", "length"))
    if match_mode == "scramble":
        # binding-scrambled novice: same acquired questions + answer strings,
        # deranged pairing, so answer-string producibility AND question
        # difficulty are identical and only the pretrained q->a binding differs.
        novice = match_novice_by_scramble(acquired, cfg.seed)
    elif match_mode == "answer_logprob":
        # difficulty-match on the base's unconditional answer log-prob (a
        # learnability proxy) rather than only answer length.
        acq_lp = _base_answer_logprob(base, acquired, cfg)
        nov_lp = _base_answer_logprob(base, unknown, cfg)
        novice = match_novice_by_score(acquired, unknown, acq_lp, nov_lp,
                                       cfg.seed, n_bins=max(n_bins, 8))
    else:
        novice = match_novice_to_acquired(acquired, unknown, tokenizer,
                                          cfg.seed, n_bins)
    if len(novice) < len(acquired):
        raise SystemExit(
            f"realknow: only {len(novice)} base-unknown items to match "
            f"{len(acquired)} acquired; enlarge rk_pool_size."
        )
    diag = {
        "pool_size": len(pool),
        "base_known": len(known),
        "base_unknown": len(unknown),
        "base_known_frac": float(len(known) / max(1, len(pool))),
        "acquired_ans_tok_lens": [
            len(tokenizer(" " + str(it["answers"][0]), add_special_tokens=False).input_ids)
            for it in acquired],
        "novice_ans_tok_lens": [
            len(tokenizer(" " + str(it["answers"][0]), add_special_tokens=False).input_ids)
            for it in novice],
    }
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps({
        "acquired_ids": [str(it["id"]) for it in acquired],
        "novice_ids": [str(it["id"]) for it in novice],
        "disjoint_known_ids": [str(it["id"]) for it in disjoint_known],
        # synthetic (scramble) novices are not in the pool -> persist full dicts
        "novice_items": novice if match_mode == "scramble" else None,
        "diag": diag,
    }, indent=2))
    logger.info("realknow split built: base-known %.3f (%d/%d); %d acquired / "
                "%d novice / %d disjoint-known -> %s", diag["base_known_frac"],
                len(known), len(pool), len(acquired), len(novice),
                len(disjoint_known), sp)
    return {"acquired": acquired, "novice": novice,
            "disjoint_known": disjoint_known, "diag": diag}


def run_realknow_memory(cfg: ExperimentConfig, branch: str,
                        force: bool = False) -> Dict:
    if branch not in BRANCHES:
        raise ValueError(branch)
    out_path = result_path(cfg, branch)
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    t0 = time.time()
    _seed_everything(cfg.seed)
    kw = cfg.method_kwargs or {}
    post_b_samples = int(kw.get("cm_post_b_samples", 16))
    budgets = [int(k) for k in kw.get("cm_restudy_budgets", [2, 4, 8, 16, 32, 64, 128, 256])]
    # Interference (phase B) method: "sft" (default, the eviction-prone update)
    # or "grpo" (the on-policy update predicted to preserve support). There is no
    # phase-A acquisition here (the knowledge pre-exists), and the restudy
    # recovery operator always stays SFT, so the only thing that varies across
    # arms is the *interference* geometry.
    b_method = str(kw.get("cm_b_method", "sft"))
    b_method_kwargs = dict(kw.get("cm_b_method_kwargs", {}))

    base, ft, trainable, tokenizer = build_models(cfg)

    split = build_realknow_split(base, cfg, tokenizer)
    acquired_task = build_qa_task("realknow_acquired", split["acquired"])
    novice_task = build_qa_task("realknow_novice", split["novice"])
    # Each branch restudies ITS OWN set: acquired = base-known-then-evicted,
    # novice = base-unknown-learned-from-scratch.
    target_task = acquired_task if branch == "acquired" else novice_task
    # rk_restudy_target="paraphrase": restudy on PARAPHRASED questions but eval on
    # the ORIGINAL surface -> tests whether the trace is semantic (transfers
    # across phrasing) or surface-form. Paraphrases are logged for audit.
    restudy_target = str(kw.get("rk_restudy_target", "self"))
    if restudy_target == "paraphrase":
        from .data.realknow import build_paraphrase_restudy_task
        items = split["acquired"] if branch == "acquired" else split["novice"]
        paraphrases = _paraphrase_questions(base, items, cfg)
        n_changed = sum(1 for it, p in zip(items, paraphrases)
                        if p.lower() != str(it["question"]).lower())
        logger.info("[%s] paraphrase restudy: %d/%d questions reworded; samples:",
                    branch, n_changed, len(items))
        for it, p in list(zip(items, paraphrases))[:8]:
            logger.info("    orig: %s || para: %s", str(it["question"])[:80], p[:80])
        target_task = build_paraphrase_restudy_task(
            f"realknow_{branch}_paraphrase", items, paraphrases)
    elif restudy_target == "disjoint_known":
        # interface-vs-item control: restudy a DISJOINT base-known set M'' but
        # read recall on the original target M (no restudy of M). If M recovers
        # from M''-restudy alone, the savings is output-interface restoration,
        # not an item-specific trace. Only meaningful for the acquired branch
        # (M'' is base-known); the novice keeps its own target.
        from .data.realknow import build_disjoint_restudy_task
        mpp = split.get("disjoint_known") or []
        if branch == "acquired" and mpp:
            target_task = build_disjoint_restudy_task(
                "realknow_acquired_disjoint", mpp, split["acquired"])
            logger.info("[acquired] interface control: restudy %d disjoint base-known "
                        "items, eval recall on the %d acquired items",
                        len(mpp), len(split["acquired"]))
    result: Dict = {
        "config": cfg.to_dict(),
        "branch": branch,
        "b_method": b_method,
        "dataset": "squad_v2_closedbook",
        "split": {
            "acquired": len(acquired_task.eval_examples),
            "novice": len(novice_task.eval_examples),
            "diag": split.get("diag", {}),
        },
    }

    # Phase A. Pretrained design (default): NONE -- the knowledge pre-exists, so
    # baseline recall is acquired~high / novice~0 by construction. Randomized
    # design: SFT the ACQUIRED set A (always, in both branches, so the two
    # branches share the identical phase-A(A)+interference checkpoint and differ
    # only in restudy target); A and B are matched base-unknown items randomly
    # assigned, so acquisition history is the manipulated variable.
    if str(kw.get("rk_design", "pretrained")) == "randomized":
        pa_steps = int(kw.get("rk_phase_a_steps", cfg.n_train_steps))
        tm1 = _train(trainable, tokenizer, acquired_task, cfg, pa_steps, cfg.seed)
        result["phase1_final_loss"] = tm1.get("final_loss")
        baseline = _eval_open(ft, target_task, cfg)
        result["post_A"] = {"own_code": baseline, "target_code": baseline}
        logger.info("[%s] RANDOMIZED phase-A trained acquired set A (%d steps); "
                    "post-A target-recall=%.3f", branch, pa_steps, baseline["greedy"])
    else:
        baseline = _eval_open(base, target_task, cfg)
        result["phase1_final_loss"] = None
        result["post_A"] = {"own_code": baseline, "target_code": baseline}
        logger.info("[%s] baseline (no phase-A) target-recall=%.3f",
                    branch, baseline["greedy"])

    # Interference (phase B, shared, identical across branches): a sharp SFT
    # update on real DBpedia single-label classification -- the same task the
    # permanent floor uses -- meant to behaviorally evict the base-known set.
    task_b = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    b_target = kw.get("cm_b_target_acc")
    if b_target is not None:
        # Accuracy-calipered interference (mirrors facts_memory): train phase B
        # in chunks and stop at the first checkpoint reaching the target
        # B-accuracy, so every branch lands at matched interference difficulty.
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
        "target_code": _eval_open(ft, target_task, cfg, n_best=post_b_samples),
    }
    # Per-item post-interference target log-prob P(answer|question) under the
    # interfered model = each item's *residual accessibility* before restudy.
    # Enables the post-interference matched-restoration analysis (subsample
    # acquired/novice to matched residual log-prob, then compare savings), which
    # controls for "faster relearning is just residual sub-threshold mass".
    try:
        from .codebook_memory import _mean_logliks
        _pairs = [(p, " " + str(g)) for p, g in target_task.eval_examples]
        result["post_B"]["target_logprob_per_item"] = _mean_logliks(
            ft, _pairs, cfg.seq_len, batch_size=max(1, min(cfg.gen_batch_size, 8)))
    except Exception as _e:  # logging is best-effort; never fail the run on it
        logger.warning("post-B target logprob logging skipped: %s", _e)
    result["code_drop"] = (result["post_A"]["target_code"]["greedy"]
                           - result["post_B"]["target_code"]["greedy"])
    logger.info("[%s] B=%.3f post-B target=%.3f reach%d=%.3f code_drop=%.3f",
                branch, result["b_task_acc"],
                result["post_B"]["target_code"]["greedy"], post_b_samples,
                result["post_B"]["target_code"].get("reach", float("nan")),
                result["code_drop"])

    # Eviction-depth probe: stop after interference to read code_drop without
    # paying for the restudy recovery curve. Used to confirm the interference
    # actually evicts the base-known set before committing the full grid.
    if bool(kw.get("cm_stop_after_b", False)):
        result["status"] = "interference_only"
        result["wall_time_sec"] = time.time() - t0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        logger.info("[%s] stop_after_b: code_drop=%.3f", branch, result["code_drop"])
        return result

    from . import checkpoint as ckpt
    post_b_dir = ckpt.ckpt_dir(cfg, f"realknow_{branch}_postB")
    ckpt.save(trainable, post_b_dir)

    # Relearning-STEPS-to-threshold savings (Ebbinghaus savings), identical to
    # facts_memory: independent facts do not generalize across a subset, so the
    # meaningful budget is the number of restudy *gradient steps* on the full
    # target set, not the number of distinct facts. From the identical post-B
    # checkpoint we restudy the whole target set for k steps and read recall; the
    # acquired branch, if it retains a latent trace, reaches threshold in fewer
    # steps than the novice learning its set from scratch. Each k reloads post-B
    # so the budgets are independent (cost = steps-to-tau in analysis).
    # Restudy learning rate: defaults to cfg.lr, but can be set independently via
    # cm_restudy_lr. Larger models can need a gentler restudy LR than the
    # interference LR, or the acquired curve plateaus below its true ceiling.
    restudy_lr = kw.get("cm_restudy_lr")
    restudy_cfg = dataclasses.replace(cfg, lr=float(restudy_lr)) if restudy_lr else cfg
    curve = []
    for k in budgets:
        ckpt.load_into(trainable, post_b_dir)
        _train(trainable, tokenizer, target_task, restudy_cfg, k, cfg.seed + k)
        score = _eval_open(ft, target_task, cfg)
        curve.append({"k": k, "steps": k, "target_code": score})
        logger.info("[%s] restudy steps=%d target=%.3f", branch, k, score["greedy"])
    result["restudy"] = curve
    result["wall_time_sec"] = time.time() - t0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("REALKNOW MEMORY %s done -> %s", branch, out_path)
    return result


def interaction_contrast(acquired_direct: float, acquired_disjoint: float,
                         novice_direct: float, novice_disjoint: float) -> float:
    """Difference-in-differences identifying acquisition-specific restoration."""
    return ((acquired_direct - acquired_disjoint)
            - (novice_direct - novice_disjoint))


def restorer_acquisition_effect(acquired_target_after_acquired: float,
                                withheld_target_after_acquired: float,
                                acquired_target_after_withheld: float,
                                withheld_target_after_withheld: float) -> float:
    """Difference-in-differences for whether the restorer was acquired earlier."""
    return ((acquired_target_after_acquired - withheld_target_after_acquired)
            - (acquired_target_after_withheld - withheld_target_after_withheld))


def run_realknow_interaction(cfg: ExperimentConfig, force: bool = False) -> Dict:
    """Run acquisition x restudy from one shared post-interference checkpoint.

    A, B, and C are randomly drawn base-unknown sets. Phase A teaches A and C,
    while B remains never acquired. After common interference, each restudy
    budget independently trains A, B, or C. Training C is the shared disjoint
    interface repair; evaluating that same C-restudied checkpoint on A and B
    yields the two disjoint cells without a checkpoint or optimizer confound.
    """
    out_path = interaction_result_path(cfg)
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    kw = cfg.method_kwargs or {}
    if str(kw.get("rk_design")) != "randomized_interaction":
        raise ValueError("realknow-interaction requires rk_design=randomized_interaction")
    t0 = time.time()
    _seed_everything(cfg.seed)
    budgets = [int(k) for k in kw.get(
        "cm_restudy_budgets", [2, 4, 8, 16, 32, 64, 128, 256])]
    post_b_samples = int(kw.get("cm_post_b_samples", 16))
    b_method = str(kw.get("cm_b_method", "sft"))
    b_method_kwargs = dict(kw.get("cm_b_method_kwargs", {}))

    base, ft, trainable, tokenizer = build_models(cfg)
    split = build_realknow_split(base, cfg, tokenizer)
    items_a = split["acquired"]
    items_b = split["novice"]
    items_c = split.get("disjoint_known") or []
    if not items_c:
        raise RuntimeError("randomized interaction split did not create set C")

    task_a = build_qa_task("realknow_interaction_A", items_a)
    task_b_novice = build_qa_task("realknow_interaction_B", items_b)
    task_c = build_qa_task("realknow_interaction_C", items_c)
    phase_a_task = build_qa_task("realknow_interaction_phaseA", items_a + items_c)

    pa_steps = int(kw.get("rk_phase_a_steps", 600))
    # Acquisition LR can be pinned independently (cm_acquire_lr) so that an
    # interference-LR sweep does not also change how A/C were learned.
    acquire_lr = kw.get("cm_acquire_lr")
    acquire_cfg = dataclasses.replace(cfg, lr=float(acquire_lr)) if acquire_lr else cfg
    tm1 = _train(trainable, tokenizer, phase_a_task, acquire_cfg, pa_steps, cfg.seed)
    post_a = {
        "acquired_A": _eval_open(ft, task_a, cfg),
        "novice_B": _eval_open(ft, task_b_novice, cfg),
        "acquired_C": _eval_open(ft, task_c, cfg),
    }
    logger.info("[interaction] post-A A=%.3f B=%.3f C=%.3f",
                post_a["acquired_A"]["greedy"], post_a["novice_B"]["greedy"],
                post_a["acquired_C"]["greedy"])

    interference_task = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    tm2 = _train(trainable, tokenizer, interference_task, cfg, cfg.n_train_steps,
                 cfg.seed, method=b_method, method_kwargs=b_method_kwargs)
    b_acc = _eval_new_task(ft, interference_task, cfg)
    post_b = {
        "acquired_A": _eval_open(ft, task_a, cfg, n_best=post_b_samples),
        "novice_B": _eval_open(ft, task_b_novice, cfg, n_best=post_b_samples),
        "acquired_C": _eval_open(ft, task_c, cfg, n_best=post_b_samples),
    }
    logger.info("[interaction] post-B A=%.3f B=%.3f C=%.3f; B-task=%.3f",
                post_b["acquired_A"]["greedy"], post_b["novice_B"]["greedy"],
                post_b["acquired_C"]["greedy"], b_acc)

    from . import checkpoint as ckpt
    post_b_dir = ckpt.ckpt_dir(cfg, "realknow_interaction_postB")
    ckpt.save(trainable, post_b_dir)

    # Cheap interference-depth calibration: measure the factorial's shared
    # post-B checkpoint before paying for three independent restudy arms at
    # every budget.  Calibration uses a separate output directory, so a later
    # full factorial cannot silently consume this partial artifact.
    if bool(kw.get("rk_stop_after_b", False)):
        result: Dict = {
            "config": cfg.to_dict(),
            "design": "randomized_interaction",
            "status": "interference_only",
            "dataset": "squad_v2_closedbook",
            "split": {"A": len(items_a), "B": len(items_b), "C": len(items_c),
                      "diag": split.get("diag", {})},
            "phase1_final_loss": tm1.get("final_loss"),
            "phase2_final_loss": tm2.get("final_loss"),
            "b_task_acc": b_acc,
            "post_A": post_a,
            "post_B": post_b,
            "restudy": [],
            "wall_time_sec": time.time() - t0,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        logger.info("REALKNOW INTERACTION calibration done -> %s", out_path)
        return result

    restudy_lr = kw.get("cm_restudy_lr")
    restudy_cfg = dataclasses.replace(cfg, lr=float(restudy_lr)) if restudy_lr else cfg
    curve = []
    for k in budgets:
        # Direct acquired cell: restudy A, evaluate A.
        ckpt.load_into(trainable, post_b_dir)
        _train(trainable, tokenizer, task_a, restudy_cfg, k, cfg.seed + k)
        a_direct = _eval_open(ft, task_a, cfg)["greedy"]

        # Direct novice cell: restudy B, evaluate B.
        ckpt.load_into(trainable, post_b_dir)
        _train(trainable, tokenizer, task_b_novice, restudy_cfg, k, cfg.seed + k)
        b_direct = _eval_open(ft, task_b_novice, cfg)["greedy"]

        # Identical disjoint repair for both histories: restudy C once, then read
        # both A and B. This is the crucial common-interface comparison.
        ckpt.load_into(trainable, post_b_dir)
        _train(trainable, tokenizer, task_c, restudy_cfg, k, cfg.seed + k)
        a_disjoint = _eval_open(ft, task_a, cfg)["greedy"]
        b_disjoint = _eval_open(ft, task_b_novice, cfg)["greedy"]
        interaction = interaction_contrast(
            a_direct, a_disjoint, b_direct, b_disjoint)
        curve.append({
            "k": k,
            "steps": k,
            "acquired_direct": a_direct,
            "acquired_disjoint": a_disjoint,
            "novice_direct": b_direct,
            "novice_disjoint": b_disjoint,
            "interaction": interaction,
        })
        logger.info("[interaction] k=%d A(dir/dis)=%.3f/%.3f "
                    "B(dir/dis)=%.3f/%.3f DiD=%+.3f", k, a_direct,
                    a_disjoint, b_direct, b_disjoint, interaction)

    result: Dict = {
        "config": cfg.to_dict(),
        "design": "randomized_interaction",
        "dataset": "squad_v2_closedbook",
        "split": {"A": len(items_a), "B": len(items_b), "C": len(items_c),
                  "diag": split.get("diag", {})},
        "phase1_final_loss": tm1.get("final_loss"),
        "phase2_final_loss": tm2.get("final_loss"),
        "b_task_acc": b_acc,
        "post_A": post_a,
        "post_B": post_b,
        "restudy": curve,
        "wall_time_sec": time.time() - t0,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("REALKNOW INTERACTION done -> %s", out_path)
    return result


def run_realknow_transfer(cfg: ExperimentConfig, force: bool = False) -> Dict:
    """Test whether cross-item recovery depends on the restorer's acquisition.

    Reuse the saved post-interference checkpoint from the randomized factorial.
    Equal-sized, disjoint subsets define acquired target A, withheld target B,
    acquired restorer C, and withheld restorer D. Each budget compares direct
    restudy with C-restudy, D-restudy, and C-restudy under a different prompt
    syntax. This separates generic QA adaptation from reinstatement specific to
    a previously acquired restorer and tests transfer across surface formats.
    """
    out_path = transfer_result_path(cfg)
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    kw = cfg.method_kwargs or {}
    if str(kw.get("rk_design")) != "randomized_interaction":
        raise ValueError("realknow-transfer requires rk_design=randomized_interaction")
    t0 = time.time()
    _seed_everything(cfg.seed)
    budgets = [int(k) for k in kw.get(
        "cm_restudy_budgets", [2, 4, 8, 16, 32, 64, 128, 256])]
    set_size = int(kw.get("rk_transfer_set_size", 75))

    base, ft, trainable, tokenizer = build_models(cfg)
    split = build_realknow_split(base, cfg, tokenizer)
    acquired = split["acquired"]
    withheld = split["novice"]
    acquired_restorers = split.get("disjoint_known") or []
    if (len(acquired) < set_size or len(withheld) < 2 * set_size
            or len(acquired_restorers) < set_size):
        raise RuntimeError(
            "transfer test needs |A|>=n, |B|>=2n, and |C|>=n; got "
            f"{len(acquired)}, {len(withheld)}, {len(acquired_restorers)} for n={set_size}")

    items_a = acquired[:set_size]
    items_b = withheld[:set_size]
    items_c = acquired_restorers[:set_size]
    items_d = withheld[set_size:2 * set_size]
    task_a = build_qa_task("realknow_transfer_A_acquired_target", items_a)
    task_b = build_qa_task("realknow_transfer_B_withheld_target", items_b)
    task_c = build_qa_task("realknow_transfer_C_acquired_restorer", items_c)
    task_d = build_qa_task("realknow_transfer_D_withheld_restorer", items_d)
    task_c_alt = build_disjoint_restudy_task(
        "realknow_transfer_C_cross_format", items_c, items_a,
        train_prompt_fn=alternate_qa_prompt)

    from . import checkpoint as ckpt
    post_b_dir = ckpt.ckpt_dir(cfg, "realknow_interaction_postB")
    if not ckpt.has_checkpoint(post_b_dir):
        raise RuntimeError(f"missing shared post-interference checkpoint: {post_b_dir}")
    ckpt.load_into(trainable, post_b_dir)
    post_b = {
        "acquired_target_A": _eval_open(ft, task_a, cfg),
        "withheld_target_B": _eval_open(ft, task_b, cfg),
        "acquired_restorer_C": _eval_open(ft, task_c, cfg),
        "withheld_restorer_D": _eval_open(ft, task_d, cfg),
    }

    restudy_lr = kw.get("cm_restudy_lr")
    restudy_cfg = dataclasses.replace(cfg, lr=float(restudy_lr)) if restudy_lr else cfg

    def train_and_read(train_task: NewTask, k: int) -> Tuple[float, float]:
        if not ckpt.load_into(trainable, post_b_dir):
            raise RuntimeError(f"could not reload checkpoint: {post_b_dir}")
        _train(trainable, tokenizer, train_task, restudy_cfg, k, cfg.seed + k)
        return (_eval_open(ft, task_a, cfg)["greedy"],
                _eval_open(ft, task_b, cfg)["greedy"])

    curve = []
    for k in budgets:
        a_direct, _ = train_and_read(task_a, k)
        _, b_direct = train_and_read(task_b, k)
        a_after_c, b_after_c = train_and_read(task_c, k)
        a_after_d, b_after_d = train_and_read(task_d, k)
        a_after_c_alt, b_after_c_alt = train_and_read(task_c_alt, k)
        acquired_restorer_gap = a_after_c - b_after_c
        withheld_restorer_gap = a_after_d - b_after_d
        restorer_effect = restorer_acquisition_effect(
            a_after_c, b_after_c, a_after_d, b_after_d)
        curve.append({
            "k": k,
            "steps": k,
            "acquired_direct": a_direct,
            "withheld_direct": b_direct,
            "acquired_after_acquired_restorer": a_after_c,
            "withheld_after_acquired_restorer": b_after_c,
            "acquired_after_withheld_restorer": a_after_d,
            "withheld_after_withheld_restorer": b_after_d,
            "acquired_after_cross_format_restorer": a_after_c_alt,
            "withheld_after_cross_format_restorer": b_after_c_alt,
            "acquired_restorer_gap": acquired_restorer_gap,
            "withheld_restorer_gap": withheld_restorer_gap,
            "restorer_acquisition_effect": restorer_effect,
            "cross_format_acquired_gap": a_after_c_alt - b_after_c_alt,
        })
        logger.info(
            "[transfer] k=%d direct A/B=%.3f/%.3f; C-restored A/B=%.3f/%.3f; "
            "D-restored A/B=%.3f/%.3f; alt-C A/B=%.3f/%.3f; restorer DiD=%+.3f",
            k, a_direct, b_direct, a_after_c, b_after_c, a_after_d, b_after_d,
            a_after_c_alt, b_after_c_alt, restorer_effect)

    result: Dict = {
        "config": cfg.to_dict(),
        "design": "restorer_acquisition_transfer",
        "dataset": "squad_v2_closedbook",
        "source_checkpoint": str(post_b_dir),
        "split": {
            "A_acquired_target": len(items_a),
            "B_withheld_target": len(items_b),
            "C_acquired_restorer": len(items_c),
            "D_withheld_restorer": len(items_d),
            "item_ids": {
                "A": [str(x["id"]) for x in items_a],
                "B": [str(x["id"]) for x in items_b],
                "C": [str(x["id"]) for x in items_c],
                "D": [str(x["id"]) for x in items_d],
            },
        },
        "post_B": post_b,
        "restudy": curve,
        "wall_time_sec": time.time() - t0,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("REALKNOW TRANSFER done -> %s", out_path)
    return result


def run_realknow_syntax(cfg: ExperimentConfig, force: bool = False) -> Dict:
    """Controlled prompt-syntax sweep from the randomized post-B checkpoint.

    The restorer facts, targets, optimizer, and budgets are held fixed. Only the
    answer-interface wrapper used to restudy acquired set C changes. Before any
    restudy, the function measures the exact LoRA SFT-gradient cosine of each C
    format to acquired target A, withheld target B, and canonical C. Recovery is
    then read on canonical A/B, while C recall is read in both training and
    canonical formats. This turns the former single alternate-prompt check into
    a quantitative syntax-distance/gradient-alignment sweep.
    """
    out_path = syntax_result_path(cfg)
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    kw = cfg.method_kwargs or {}
    if str(kw.get("rk_design")) != "randomized_interaction":
        raise ValueError("realknow-syntax requires rk_design=randomized_interaction")
    t0 = time.time()
    _seed_everything(cfg.seed)
    budgets = [int(k) for k in kw.get(
        "rk_syntax_budgets", [2, 8, 32, 128])]
    set_size = int(kw.get("rk_transfer_set_size", 75))
    gradient_n = int(kw.get("rk_syntax_gradient_n", 8))
    variant_names = list(kw.get("rk_syntax_variants", list(SYNTAX_PROMPT_FNS)))
    unknown = [name for name in variant_names if name not in SYNTAX_PROMPT_FNS]
    if unknown:
        raise ValueError(f"unknown syntax variants: {unknown}; choices={list(SYNTAX_PROMPT_FNS)}")
    if "canonical" not in variant_names:
        raise ValueError("rk_syntax_variants must include canonical")

    base, ft, trainable, tokenizer = build_models(cfg)
    split = build_realknow_split(base, cfg, tokenizer)
    acquired, withheld = split["acquired"], split["novice"]
    acquired_restorers = split.get("disjoint_known") or []
    if (len(acquired) < set_size or len(withheld) < set_size
            or len(acquired_restorers) < set_size):
        raise RuntimeError(
            "syntax sweep needs |A|, |B|, |C| >= n; got "
            f"{len(acquired)}, {len(withheld)}, {len(acquired_restorers)} for n={set_size}")

    items_a = acquired[:set_size]
    items_b = withheld[:set_size]
    items_c = acquired_restorers[:set_size]
    task_a = build_qa_task("realknow_syntax_A_acquired_target", items_a)
    task_b = build_qa_task("realknow_syntax_B_withheld_target", items_b)
    syntax_tasks = {
        name: build_prompted_qa_task(
            f"realknow_syntax_C_{name}", items_c, SYNTAX_PROMPT_FNS[name])
        for name in variant_names
    }
    canonical_c = syntax_tasks["canonical"]

    from . import checkpoint as ckpt
    post_b_dir = ckpt.ckpt_dir(cfg, "realknow_interaction_postB")
    if not ckpt.has_checkpoint(post_b_dir):
        raise RuntimeError(f"missing shared post-interference checkpoint: {post_b_dir}")
    if not ckpt.load_into(trainable, post_b_dir):
        raise RuntimeError(f"could not load checkpoint: {post_b_dir}")

    post_b = {
        "acquired_target_A": _eval_open(ft, task_a, cfg),
        "withheld_target_B": _eval_open(ft, task_b, cfg),
        "acquired_restorer_C_canonical": _eval_open(ft, canonical_c, cfg),
    }

    logger.info("[syntax] measuring post-B LoRA gradients on n=%d", gradient_n)
    grad_a, loss_a = _mean_sft_gradient(
        trainable, tokenizer, task_a, cfg, gradient_n)
    grad_b, loss_b = _mean_sft_gradient(
        trainable, tokenizer, task_b, cfg, gradient_n)
    grad_canonical, loss_canonical = _mean_sft_gradient(
        trainable, tokenizer, canonical_c, cfg, gradient_n)

    alignment: Dict[str, Dict] = {}
    for name in variant_names:
        if name == "canonical":
            grad_c, loss_c = grad_canonical, loss_canonical
        else:
            grad_c, loss_c = _mean_sft_gradient(
                trainable, tokenizer, syntax_tasks[name], cfg, gradient_n)
        cos_a = _gradient_cosine(grad_c, grad_a)
        cos_b = _gradient_cosine(grad_c, grad_b)
        cos_c = _gradient_cosine(grad_c, grad_canonical)
        alignment[name] = {
            **_prompt_surface_metrics(tokenizer, items_c, SYNTAX_PROMPT_FNS[name]),
            "gradient_cosine_to_acquired_A": cos_a,
            "gradient_cosine_to_withheld_B": cos_b,
            "gradient_cosine_to_canonical_C": cos_c,
            "gradient_alignment_contrast_A_minus_B": cos_a - cos_b,
            "sft_loss": loss_c,
            "gradient_examples": gradient_n,
        }
        logger.info("[syntax] %-18s edit=%.3f cos(A/B/canon)=%+.4f/%+.4f/%+.4f",
                    name, alignment[name]["mean_normalized_token_edit"],
                    cos_a, cos_b, cos_c)
        if name != "canonical":
            del grad_c

    del grad_a, grad_b, grad_canonical
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()

    restudy_lr = kw.get("cm_restudy_lr")
    restudy_cfg = dataclasses.replace(cfg, lr=float(restudy_lr)) if restudy_lr else cfg
    curve = []
    for name in variant_names:
        train_task = syntax_tasks[name]
        for k in budgets:
            if not ckpt.load_into(trainable, post_b_dir):
                raise RuntimeError(f"could not reload checkpoint: {post_b_dir}")
            tm = _train(trainable, tokenizer, train_task, restudy_cfg,
                        k, cfg.seed + k)
            a_recall = _eval_open(ft, task_a, cfg)["greedy"]
            b_recall = _eval_open(ft, task_b, cfg)["greedy"]
            row = {
                "format": name,
                "k": k,
                "steps": k,
                "acquired_target_A": a_recall,
                "withheld_target_B": b_recall,
                "acquired_gap": a_recall - b_recall,
                "restorer_recall_training_format": _eval_open(
                    ft, train_task, cfg)["greedy"],
                "restorer_recall_canonical": _eval_open(
                    ft, canonical_c, cfg)["greedy"],
                "final_sft_loss": tm.get("final_loss"),
                "mean_sft_loss": tm.get("mean_loss"),
            }
            curve.append(row)
            logger.info(
                "[syntax] %-18s k=%d A/B=%.3f/%.3f C(fmt/canon)=%.3f/%.3f",
                name, k, a_recall, b_recall,
                row["restorer_recall_training_format"],
                row["restorer_recall_canonical"])

    result: Dict = {
        "config": cfg.to_dict(),
        "design": "controlled_syntax_gradient_sweep",
        "dataset": "squad_v2_closedbook",
        "source_checkpoint": str(post_b_dir),
        "split": {
            "A_acquired_target": len(items_a),
            "B_withheld_target": len(items_b),
            "C_acquired_restorer": len(items_c),
            "item_ids": {
                "A": [str(x["id"]) for x in items_a],
                "B": [str(x["id"]) for x in items_b],
                "C": [str(x["id"]) for x in items_c],
            },
        },
        "post_B": post_b,
        "reference_gradient_losses": {"A": loss_a, "B": loss_b},
        "syntax_alignment": alignment,
        "restudy": curve,
        "wall_time_sec": time.time() - t0,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("REALKNOW SYNTAX done -> %s", out_path)
    return result
