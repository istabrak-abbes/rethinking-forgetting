"""Access-versus-erasure phase diagram.

This experiment extends the acquired/novice/exposure codebook protocol along
two causal axes:

* controlled pretraining history (Hugging Face model revisions), and
* update expressivity (LoRA rank or full fine-tuning).

Phase A is trained to an acquisition criterion. Phase B is one uninterrupted
AdamW trajectory; intermediate evaluation never resets optimizer state.
Snapshots are selected when held-out B accuracy first crosses preregistered
targets. At each selected snapshot, nested restudy curves measure whether prior
acquisition still makes hidden-A expertise cheaper to restore than for a
matched novice.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import logging
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from . import checkpoint as ckpt
from .codebook_memory import (
    BRANCHES,
    CONTROL_CODES,
    TARGET_CODES,
    _eval_open,
    _eval_semantic_closed,
    load_codebook_bundle,
)
from .config import ExperimentConfig
from .data.classification import _rows
from .data.tasks import load_task
from .pipeline import _eval_new_task, _seed_everything, build_models
from .training.sft import SFTSession

logger = logging.getLogger("recoverable_forgetting.phase_diagram")


def _clean_token(value: str) -> str:
    return (
        value.replace("/", "_")
        .replace(".", "p")
        .replace("+", "")
        .replace("-", "_")
        .lower()
    )


def operator_name(cfg: ExperimentConfig) -> str:
    if cfg.finetune_mode == "full":
        return "full"
    modules = cfg.lora_target_modules
    module_tag = "default" if modules is None else (
        modules if isinstance(modules, str) else "-".join(modules)
    )
    return f"lora-r{cfg.lora_r}-{_clean_token(str(module_tag))}"


def result_path(cfg: ExperimentConfig, branch: str) -> Path:
    revision = _clean_token(cfg.model_revision or "main")
    lr = _clean_token(f"{cfg.lr:.2e}")
    model = _clean_token(cfg.model_name.split("/")[-1])
    return (
        Path(cfg.output_dir)
        / "phase_diagram"
        / model
        / revision
        / operator_name(cfg)
        / f"lr-{lr}"
        / f"{branch}_seed{cfg.seed}.json"
    )


def _optimizer_kwargs(cfg: ExperimentConfig) -> Dict:
    kw = cfg.method_kwargs or {}
    return {
        "adam_beta1": float(kw.get("adam_beta1", 0.9)),
        "adam_beta2": float(kw.get("adam_beta2", 0.999)),
        "adam_eps": float(kw.get("adam_eps", 1e-8)),
        "weight_decay": float(kw.get("weight_decay", 0.01)),
    }


def _free_session(session) -> None:
    if session is not None:
        del session
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _save_progress(path: Path, result: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(path)


def _train_to_acquisition(
    model,
    tokenizer,
    task,
    ft_wrapper,
    cfg: ExperimentConfig,
    *,
    threshold: float,
    eval_every: int,
    max_steps: int,
    eval_n: int,
) -> Dict:
    session = SFTSession(
        model,
        tokenizer,
        task,
        cfg,
        seed=cfg.seed,
        optimizer_kwargs=_optimizer_kwargs(cfg),
    )
    history = []
    done = 0
    while done < max_steps:
        chunk = min(eval_every, max_steps - done)
        metrics = session.train(chunk)
        done += chunk
        score = _eval_open(
            ft_wrapper,
            dataclasses.replace(task, eval_examples=task.eval_examples[:eval_n]),
            cfg,
        )["greedy"]
        history.append(
            {
                "step": done,
                "own_code_accuracy": score,
                "loss": metrics["final_loss"],
            }
        )
        logger.info(
            "phase A step=%d own-code=%.3f threshold=%.3f",
            done,
            score,
            threshold,
        )
        if score >= threshold:
            break
    return {
        "session": session,
        "steps": done,
        "history": history,
        "passed": bool(history and history[-1]["own_code_accuracy"] >= threshold),
    }


def _snapshot_dir(root: str, index: int, target: float | None) -> str:
    tag = "final" if target is None else f"target-{target:.3f}"
    return str(Path(root) / f"{index:02d}-{tag}")


def _restudy_curve(
    model,
    tokenizer,
    ft_wrapper,
    target_task,
    snapshot: str,
    cfg: ExperimentConfig,
    budgets: List[int],
    *,
    epochs: int,
    max_steps: int,
) -> List[Dict]:
    order = np.random.default_rng(cfg.seed + 1701).permutation(
        len(target_task.sft_examples)
    )
    curve = []
    for k in budgets:
        ckpt.load_into(model, snapshot)
        subset = [
            target_task.sft_examples[int(i)]
            for i in order[: min(k, len(order))]
        ]
        steps = max(
            4,
            min(max_steps, epochs * math.ceil(len(subset) / cfg.batch_size)),
        )
        restudy_task = dataclasses.replace(target_task, sft_examples=subset)
        session = SFTSession(
            model,
            tokenizer,
            restudy_task,
            cfg,
            seed=cfg.seed + k,
            optimizer_kwargs=_optimizer_kwargs(cfg),
        )
        metrics = session.train(steps)
        score = _eval_open(ft_wrapper, target_task, cfg)
        curve.append(
            {
                "k": int(k),
                "steps": int(steps),
                "target_code": score,
                "final_loss": metrics["final_loss"],
            }
        )
        logger.info(
            "restudy snapshot=%s k=%d hidden-target=%.3f",
            Path(snapshot).name,
            k,
            score["greedy"],
        )
        del session
        _free_session(None)
    return curve


def run_phase_diagram(
    cfg: ExperimentConfig,
    branch: str,
    *,
    force: bool = False,
) -> Dict:
    if branch not in BRANCHES:
        raise ValueError(branch)
    if cfg.method != "sft":
        raise ValueError("phase-diagram discovery currently requires method=sft")
    out = result_path(cfg, branch)
    if out.exists() and not force:
        existing = json.loads(out.read_text())
        if existing.get("status") in ("complete", "acquisition_only"):
            return existing

    started = time.time()
    _seed_everything(cfg.seed)
    kw = cfg.method_kwargs or {}
    n_train = int(kw.get("pd_train_examples", cfg.n_train_examples))
    n_hidden = int(kw.get("pd_hidden_examples", 128))
    semantic_n = min(int(kw.get("pd_semantic_examples", 32)), n_hidden)
    a_threshold = float(kw.get("pd_min_acquisition", 0.85))
    a_eval_every = int(kw.get("pd_a_eval_every", 100))
    a_max_steps = int(kw.get("pd_a_max_steps", 1200))
    a_eval_n = min(int(kw.get("pd_a_eval_n", 64)), n_hidden)
    stop_after_a = bool(kw.get("pd_stop_after_a", False))
    b_eval_every = int(kw.get("pd_b_eval_every", 100))
    b_max_steps = int(kw.get("pd_b_max_steps", cfg.n_train_steps))
    b_eval_n = int(kw.get("pd_b_eval_n", 64))
    b_targets = sorted(float(x) for x in kw.get("pd_b_targets", [0.1, 0.2, 0.3]))
    post_b_samples = int(kw.get("pd_post_b_samples", 4))
    budgets = [int(x) for x in kw.get("pd_restudy_budgets", [1, 4, 16, 64])]
    restudy_epochs = int(kw.get("pd_restudy_epochs", 8))
    restudy_max_steps = int(kw.get("pd_restudy_max_steps", 128))

    bundle = load_codebook_bundle(n_train, n_hidden, cfg.seed)
    phase_a = bundle[branch if branch != "acquired" else "target"]
    _, names = _rows("dbpedia", 1, cfg.seed)
    base, ft, model, tokenizer = build_models(cfg, separate_full_base=False)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False

    result: Dict = {
        "status": "running",
        "config": cfg.to_dict(),
        "branch": branch,
        "operator": operator_name(cfg),
        "target_codes": TARGET_CODES,
        "control_codes": CONTROL_CODES,
        "split": {
            "train": n_train,
            "hidden": n_hidden,
            "semantic_hidden": semantic_n,
        },
        "trainable_params": int(
            sum(p.numel() for p in model.parameters() if p.requires_grad)
        ),
        "total_params": int(sum(p.numel() for p in model.parameters())),
        "base": {
            "target_code": _eval_open(base, bundle["target"], cfg),
            "semantic": _eval_semantic_closed(
                base, bundle["natural"], names, cfg, semantic_n
            ),
        },
    }
    _save_progress(out, result)

    acquired = _train_to_acquisition(
        model,
        tokenizer,
        phase_a,
        ft,
        cfg,
        threshold=a_threshold,
        eval_every=a_eval_every,
        max_steps=a_max_steps,
        eval_n=a_eval_n,
    )
    own_code = _eval_open(ft, phase_a, cfg)
    target_code = (
        own_code if branch == "acquired" else _eval_open(ft, bundle["target"], cfg)
    )
    result["phase_A"] = {
        "steps": acquired["steps"],
        "passed": acquired["passed"],
        "history": acquired["history"],
        "own_code": own_code,
        "target_code": target_code,
        "semantic": _eval_semantic_closed(
            ft, bundle["natural"], names, cfg, semantic_n
        ),
    }
    _save_progress(out, result)
    _free_session(acquired.pop("session"))
    if not acquired["passed"]:
        result["status"] = "invalid_acquisition"
        result["wall_time_sec"] = time.time() - started
        _save_progress(out, result)
        raise SystemExit(
            f"phase-A acquisition failed for {branch}: "
            f"{own_code['greedy']:.3f} < {a_threshold:.3f}"
        )
    if stop_after_a:
        result["status"] = "acquisition_only"
        result["wall_time_sec"] = time.time() - started
        _save_progress(out, result)
        return result

    task_b = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    # The standard task object often exposes its training rows as eval rows.
    # Construct a disjoint task instance so the phase coordinate is hidden
    # target expertise rather than memorized training accuracy.
    task_b_eval = load_task(cfg.task, n=b_eval_n, seed=cfg.seed + 20_000)
    session_b = SFTSession(
        model,
        tokenizer,
        task_b,
        cfg,
        seed=cfg.seed + 10_000,
        optimizer_kwargs=_optimizer_kwargs(cfg),
    )
    tmp_parent = os.environ.get("SLURM_TMPDIR")
    snapshot_root = tempfile.mkdtemp(prefix="rf-phase-", dir=tmp_parent)
    selected = []
    observations = []
    remaining = list(b_targets)
    done = 0

    def observe() -> Dict:
        b_acc = _eval_new_task(ft, task_b_eval, cfg, n_eval=b_eval_n)
        access = _eval_open(ft, bundle["target"], cfg, n_best=post_b_samples)
        row = {
            "b_step": done,
            "b_task_acc": b_acc,
            "target_code": access,
        }
        observations.append(row)
        logger.info(
            "phase B step=%d B=%.3f target=%.3f reach%d=%.3f",
            done,
            b_acc,
            access["greedy"],
            post_b_samples,
            access.get("reach", float("nan")),
        )
        return row

    observe()
    while done < b_max_steps:
        chunk = min(b_eval_every, b_max_steps - done)
        segment = session_b.train(chunk)
        done += chunk
        row = observe()
        row["final_loss"] = segment["final_loss"]
        while remaining and row["b_task_acc"] >= remaining[0]:
            target = remaining.pop(0)
            path = _snapshot_dir(snapshot_root, len(selected), target)
            ckpt.save(model, path)
            selected.append(
                {
                    "target_b_acc": target,
                    "b_step": done,
                    "b_task_acc": row["b_task_acc"],
                    "snapshot": path,
                    "target_code": row["target_code"],
                }
            )
        if not remaining:
            break

    if not selected or remaining:
        # Preserve the final point as a censored observation when one or more
        # preregistered target-expertise bands were not reached.
        path = _snapshot_dir(snapshot_root, len(selected), None)
        ckpt.save(model, path)
        selected.append(
            {
                "target_b_acc": None,
                "b_step": done,
                "b_task_acc": observations[-1]["b_task_acc"],
                "snapshot": path,
                "target_code": observations[-1]["target_code"],
                "censored_targets": remaining,
            }
        )
    result["phase_B_observations"] = observations
    _save_progress(out, result)
    del session_b
    _free_session(None)

    recovery = []
    for item in selected:
        ckpt.load_into(model, item["snapshot"])
        semantic = _eval_semantic_closed(
            ft, bundle["natural"], names, cfg, semantic_n
        )
        curve = _restudy_curve(
            model,
            tokenizer,
            ft,
            bundle["target"],
            item["snapshot"],
            cfg,
            budgets,
            epochs=restudy_epochs,
            max_steps=restudy_max_steps,
        )
        recovery.append(
            {
                key: value
                for key, value in item.items()
                if key != "snapshot"
            }
            | {"semantic": semantic, "restudy": curve}
        )
        result["recovery"] = recovery
        _save_progress(out, result)

    result["unreached_b_targets"] = remaining
    result["status"] = "complete"
    result["wall_time_sec"] = time.time() - started
    _save_progress(out, result)
    shutil.rmtree(snapshot_root, ignore_errors=True)
    return result
