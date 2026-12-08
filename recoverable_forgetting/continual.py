"""Sequential continual-learning protocol (TRACE / LAMOL / O-LoRA style).

Train on a sequence of tasks with a single continually-updated LoRA adapter
(no reset between tasks), and after each task evaluate ALL tasks. This yields the
R matrix R[i][j] = accuracy on task j after training through task i, from which we
report per-task performance after each task and the end-of-stream metrics:
average accuracy, average forgetting, and backward transfer (BWT).

Reuses the standard trainers (SFT/GRPO) and each task's verifier reward, so the
same decoder-relative lens (open-generation accuracy) applies here too.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from . import metrics
from .config import ExperimentConfig
from .data.tasks import load_task
from .pipeline import build_models, _seed_everything
from .training import build_method

logger = logging.getLogger("recoverable_forgetting.continual")


def _task_accuracy(ft_wrapper, task, cfg, n_eval: int = 128, temperature: float = 0.0) -> float:
    """Open-generation accuracy on a held-out slice (verifier reward)."""
    evals = task.eval_examples[:n_eval]
    if not evals:
        return float("nan")
    ok = []
    for prompt, _gold in evals:
        gen = ft_wrapper.generate(prompt, temperature=temperature, n=1,
                                  max_new_tokens=cfg.max_new_tokens)
        ok.append(task.reward(prompt, gen[0] if gen else ""))
    return float(np.mean(ok))


def _task_recovery(ft_wrapper, task, cfg, n_probes: int = 100, probes=None) -> Dict:
    """Decompose a forgotten task's drop on the FINAL model into
    sampling-recoverable / format-recoverable / truly-evicted (Mapping B):
    best-of-N sampling across temps, then few-shot + re-instruction operators.

    ``probes``: explicit (prompt, gold) list to decompose (e.g. the correct-at-j
    subset for conditioned eviction). Default: random sample of eval examples."""
    import random
    rng = random.Random(cfg.seed)
    ev = list(probes) if probes is not None else task.eval_examples[:]
    if len(ev) > n_probes:
        ev = rng.sample(ev, n_probes)
    demos = task.sft_examples[:cfg.recovery_n_shot]
    fs_prefix = "".join(f"{p}{c}\n\n" for p, c in demos)
    # Cap the few-shot prefix so n samples x (prefix+prompt) can't blow up the
    # KV cache on long-context tasks; drop demos until it fits the token budget.
    tok = getattr(ft_wrapper, "tokenizer", None)
    if tok is not None:
        while demos and len(tok(fs_prefix)["input_ids"]) > cfg.recovery_max_prompt_tokens:
            demos = demos[:-1]
            fs_prefix = "".join(f"{p}{c}\n\n" for p, c in demos)
    K = cfg.recovery_n_samples
    best_p, fs_p, ri_p = [], [], []
    first_hit = []   # samples drawn until the first correct completion
                     # (temps in config order, K per temp); None = never
    for prompt, gold in ev:
        rates = []
        hit, drawn = None, 0
        for T in cfg.recovery_temps:
            comps = ft_wrapper.generate(prompt, temperature=T, n=K,
                                        max_new_tokens=cfg.max_new_tokens, top_p=cfg.recovery_top_p)
            ok = [bool(task.reward(prompt, c)) for c in comps]
            if hit is None and any(ok):
                hit = drawn + ok.index(True) + 1
            drawn += len(comps)
            rates.append(float(np.mean(ok)) if comps else 0.0)
        best_p.append(max(rates))
        first_hit.append(hit)
        if cfg.recovery_prompt_ops:
            fc = ft_wrapper.generate(fs_prefix + prompt, temperature=cfg.recovery_prompt_temp,
                                     n=K, max_new_tokens=cfg.max_new_tokens, top_p=cfg.recovery_top_p)
            rc = ft_wrapper.generate(prompt + "\n(Give only the final answer.)",
                                     temperature=cfg.recovery_prompt_temp, n=K,
                                     max_new_tokens=cfg.max_new_tokens, top_p=cfg.recovery_top_p)
            fs_p.append(float(np.mean([task.reward(prompt, c) for c in fc])) if fc else 0.0)
            ri_p.append(float(np.mean([task.reward(prompt, c) for c in rc])) if rc else 0.0)
    best_p = np.array(best_p)
    out = {"n": len(ev), "evicted_sampling": float(np.mean(best_p <= 0)),
           "reach_at_1e6": float(np.mean(1 - (1 - best_p) ** 1_000_000))}
    # inference cost to retrieve: empirical first-hit position under the
    # sequential schedule, and the expected cost 1/p at the best temperature
    # (token cost <= samples * max_new_tokens)
    reached = best_p > 0
    out["retrieval_cost"] = {
        "per_probe_first_hit_samples": first_hit,
        "budget_samples": K * len(cfg.recovery_temps),
        "max_new_tokens": cfg.max_new_tokens,
    }
    if reached.any():
        hits = np.array([h if h is not None else np.nan for h in first_hit], float)
        exp_cost = 1.0 / np.maximum(best_p[reached], 1e-12)
        out["retrieval_cost"].update({
            "first_hit_samples_mean": float(np.nanmean(hits)),
            "first_hit_samples_median": float(np.nanmedian(hits)),
            "expected_samples_mean": float(exp_cost.mean()),
            "expected_samples_median": float(np.median(exp_cost)),
        })
    if cfg.recovery_prompt_ops and fs_p:
        fs_p, ri_p = np.array(fs_p), np.array(ri_p)
        rec_all = (best_p > 0) | (fs_p > 0) | (ri_p > 0)
        evs = best_p <= 0
        out.update({
            "fewshot_recovers_of_evicted": float(np.mean(fs_p[evs] > 0)) if evs.any() else 0.0,
            "reinstruct_recovers_of_evicted": float(np.mean(ri_p[evs] > 0)) if evs.any() else 0.0,
            "evicted_all_ops": float(np.mean(~rec_all)),
        })
    return out


def run_recondition(cfg: ExperimentConfig, sequence: List[str], force: bool = False,
                    n_screen: int = 300) -> Dict:
    """Conditioned eviction (Mapping B, rigorous form): for each discrete task j,
    identify the probes the model answered correctly RIGHT AFTER training task j
    (greedy, adapter ``after_task_j``), then run the recovery decomposition on the
    FINAL model restricted to that correct-at-j subset. This separates 'forgot'
    from 'never learned' — required before comparing eviction across methods with
    different plasticity (e.g. SFT vs GRPO). Requires the continual checkpoints."""
    out_path = Path(cfg.output_dir) / f"recondition/{cfg.model_name.split('/')[-1].lower()}_" \
        f"{'-'.join(sequence)}_{cfg.method}_seed{cfg.seed}.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    t0 = time.time()
    _seed_everything(cfg.seed)
    tasks = [load_task(t, n=cfg.n_train_examples, seed=cfg.seed) for t in sequence]
    base_w, ft_w, trainable, tok = build_models(cfg)
    from . import checkpoint as ckpt
    final_dir = ckpt.ckpt_dir(cfg, f"after_task_{len(sequence) - 1}")
    if not ckpt.has_checkpoint(final_dir):
        raise SystemExit(f"no final checkpoint at {final_dir} — run the continual job first")

    partial_path = out_path.with_suffix(".partial.json")
    recon: Dict[str, Dict] = {}
    if cfg.resume and partial_path.exists():
        recon = json.loads(partial_path.read_text())
    for j, task in enumerate(tasks):
        if sequence[j] in recon:
            continue
        if task.free_form:
            recon[sequence[j]] = {"skipped": "free_form", "metric": task.metric}
            continue
        # 1) correct-at-j screen (greedy) under the after-task-j adapter
        ckpt.load_into(trainable, ckpt.ckpt_dir(cfg, f"after_task_{j}"))
        known = []
        for prompt, gold in task.eval_examples[:n_screen]:
            gen = ft_w.generate(prompt, temperature=0.0, n=1,
                                max_new_tokens=cfg.max_new_tokens)
            if task.reward(prompt, gen[0] if gen else ""):
                known.append((prompt, gold))
        # 2) recovery decomposition on the FINAL model, restricted to that subset
        ckpt.load_into(trainable, final_dir)
        entry: Dict = {"n_screen": n_screen, "n_known_at_j": len(known),
                       "known_rate_at_j": len(known) / max(n_screen, 1)}
        if known:
            entry.update(_task_recovery(ft_w, task, cfg, probes=known))
        recon[sequence[j]] = entry
        logger.info("recondition[%s]: %s", sequence[j], entry)
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        partial_path.write_text(json.dumps(recon))

    result = {"config": cfg.to_dict(), "sequence": sequence, "n_screen": n_screen,
              "conditioned_recovery": recon, "wall_time_sec": time.time() - t0}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    partial_path.unlink(missing_ok=True)
    logger.info("RECONDITION done -> %s", out_path)
    return result


def run_cardinality(cfg: ExperimentConfig, sequence: List[str], force: bool = False,
                    n_screen: int = 300) -> Dict:
    """Answer-space cardinality control (TRACE numeric tasks). Bucket numglue
    probes by gold-answer size (small = integer in -99..99, large = everything
    else, incl. decimals) and run the recovery decomposition separately on the
    never-learned-at-j and correct-at-j subsets of each bucket, on the FINAL
    model. If reachability is governed by answer-space cardinality rather than
    'numeric reasoning', never-learned small-answer probes behave like
    classification labels (mostly reachable under sampling) while never-learned
    large-answer probes do not. Requires the continual checkpoints."""
    import re
    out_path = Path(cfg.output_dir) / f"cardinality/{cfg.model_name.split('/')[-1].lower()}_" \
        f"{'-'.join(sequence)}_{cfg.method}_seed{cfg.seed}.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    t0 = time.time()
    _seed_everything(cfg.seed)
    tasks = [load_task(t, n=cfg.n_train_examples, seed=cfg.seed) for t in sequence]
    base_w, ft_w, trainable, tok = build_models(cfg)
    from . import checkpoint as ckpt
    final_dir = ckpt.ckpt_dir(cfg, f"after_task_{len(sequence) - 1}")
    if not ckpt.has_checkpoint(final_dir):
        raise SystemExit(f"no final checkpoint at {final_dir} — run the continual job first")

    def small(gold) -> bool:
        return re.fullmatch(r"\s*-?\d{1,2}\s*", str(gold)) is not None

    partial_path = out_path.with_suffix(".partial.json")
    res: Dict[str, Dict] = {}
    if cfg.resume and partial_path.exists():
        res = json.loads(partial_path.read_text())
    for j, task in enumerate(tasks):
        name = sequence[j]
        if "numglue" not in name or name in res:
            continue
        ckpt.load_into(trainable, ckpt.ckpt_dir(cfg, f"after_task_{j}"))
        known, never = [], []
        for prompt, gold in task.eval_examples[:n_screen]:
            gen = ft_w.generate(prompt, temperature=0.0, n=1,
                                max_new_tokens=cfg.max_new_tokens)
            (known if task.reward(prompt, gen[0] if gen else "") else never
             ).append((prompt, gold))
        ckpt.load_into(trainable, final_dir)
        entry: Dict = {"n_screen": n_screen, "n_known_at_j": len(known)}
        for sub_name, subset, cap in (("never", never, 60), ("known", known, 40)):
            for b_name, keep in (("small", small), ("large", lambda g: not small(g))):
                probes = [(p, g) for p, g in subset if keep(g)]
                entry[f"{sub_name}_{b_name}_n"] = len(probes)
                if probes:
                    entry[f"{sub_name}_{b_name}"] = _task_recovery(
                        ft_w, task, cfg, n_probes=cap, probes=probes)
        res[name] = entry
        logger.info("cardinality[%s]: %s", name,
                    {k: v for k, v in entry.items() if k.endswith("_n") or "known" in k})
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        partial_path.write_text(json.dumps(res))

    result = {"config": cfg.to_dict(), "sequence": sequence, "n_screen": n_screen,
              "cardinality": res, "wall_time_sec": time.time() - t0}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    partial_path.unlink(missing_ok=True)
    logger.info("CARDINALITY done -> %s", out_path)
    return result


def run_continual(cfg: ExperimentConfig, sequence: List[str], force: bool = False) -> Dict:
    """``sequence`` is the ordered list of new-task keys to learn continually."""
    out_path = Path(cfg.output_dir) / f"continual/{cfg.model_name.split('/')[-1].lower()}_" \
        f"{'-'.join(sequence)}_{cfg.method}_seed{cfg.seed}.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    t0 = time.time()
    _seed_everything(cfg.seed)
    tasks = [load_task(t, n=cfg.n_train_examples, seed=cfg.seed) for t in sequence]
    base_w, ft_w, trainable, tok = build_models(cfg)  # one LoRA adapter, continually updated
    N = len(tasks)

    from . import checkpoint as ckpt
    state_path = ckpt.ckpt_dir(cfg, "continual_state.json")
    R = np.full((N, N), np.nan)
    train_log = []
    start = 0
    # resume: load partial R + train_log + the adapter after the last done task
    st = ckpt.load_continual_state(state_path) if cfg.resume else None
    if st and st.get("sequence") == sequence:
        R = np.array(st["R"], float)
        train_log = st["train_log"]
        start = st["completed"]
        adir = ckpt.ckpt_dir(cfg, f"after_task_{start-1}") if start > 0 else None
        if adir and ckpt.has_checkpoint(adir):
            ckpt.load_into(trainable, adir)
            logger.info("Resumed continual run at task %d/%d (adapter %s)", start, N, adir)

    for i in range(start, N):
        task = tasks[i]
        logger.info("=== Continual step %d/%d: training on %s ===", i + 1, N, sequence[i])
        m = build_method(cfg).fit(trainable, tok, task)   # continues on the same adapter
        train_log.append({"task": sequence[i],
                          "metric": {k: v for k, v in m.items() if not k.endswith("_history")}})
        for j, etask in enumerate(tasks):
            R[i, j] = _task_accuracy(ft_w, etask, cfg)
        logger.info("After %s: per-task acc = %s", sequence[i],
                    {sequence[j]: round(float(R[i, j]), 3) for j in range(N)})
        if cfg.checkpoint:                       # save adapter + partial state per task
            ckpt.save(trainable, ckpt.ckpt_dir(cfg, f"after_task_{i}"))
            ckpt.save_continual_state(state_path, {
                "sequence": sequence, "completed": i + 1,
                "R": np.where(np.isnan(R), None, R).tolist(), "train_log": train_log})

    cm = metrics.continual_metrics(R, task_names=sequence)
    # Mapping B: decompose each forgotten task's drop on the FINAL model into
    # sampling- / format-recoverable / truly-evicted. This is expensive (best-of-N
    # x temps x prompt-ops over every task), so persist it incrementally: each
    # task's result is checkpointed into the continual state, and a resubmit after
    # preemption/OOM skips already-decomposed tasks instead of restarting.
    recovery = None
    if cfg.recovery_on_forgotten:
        recovery = dict((st or {}).get("recovery") or {}) if cfg.resume else {}
        for j, etask in enumerate(tasks):
            if sequence[j] in recovery:
                continue
            if etask.free_form:
                # continuous-reward tasks (rouge/editsim): support eviction /
                # Forget@k are ill-defined, and the long generation prompts blow
                # up the recovery KV cache -> skip the decomposition here.
                recovery[sequence[j]] = {"skipped": "free_form", "metric": etask.metric}
                logger.info("recovery[%s]: skipped (free-form / %s)", sequence[j], etask.metric)
                continue
            recovery[sequence[j]] = _task_recovery(ft_w, etask, cfg)
            logger.info("recovery[%s]: %s", sequence[j], recovery[sequence[j]])
            if cfg.checkpoint:
                ckpt.save_continual_state(state_path, {
                    "sequence": sequence, "completed": N,
                    "R": np.where(np.isnan(R), None, R).tolist(),
                    "train_log": train_log, "recovery": recovery})
    result = {
        "config": cfg.to_dict(),
        "sequence": sequence,
        "train_log": train_log,
        **cm,
        "recovery_on_forgotten": recovery,
        "wall_time_sec": time.time() - t0,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("CONTINUAL  avg_acc=%.3f  avg_forgetting=%.3f  BWT=%.3f  -> %s",
                cm["average_accuracy"], cm["average_forgetting"], cm["bwt"], out_path)
    return result
