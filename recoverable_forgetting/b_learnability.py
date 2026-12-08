"""Phase-B-only learnability diagnostic.

The access/erasure phase diagram is only identified when the interference task
is learned on held-out examples.  This pilot removes Phase A entirely and asks
whether each update operator can learn the exact same Phase-B task.  It keeps a
single optimizer trajectory and records:

* greedy exact-match accuracy on training and disjoint held-out prompts,
* teacher-forced completion-token accuracy and negative log likelihood,
* digit-level answer similarity, and
* exact accuracy stratified by whether the addition requires a carry.

A periodic held-out crossing is confirmed on a larger disjoint evaluation set
before the run is declared successful.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .config import ExperimentConfig
from .data.tasks import _extract_answer, _extract_int, load_task
from .phase_diagram import _clean_token, _optimizer_kwargs, operator_name
from .pipeline import _seed_everything, build_models
from .training.sft import SFTSession

logger = logging.getLogger("recoverable_forgetting.b_learnability")

_ADDENDS_RE = re.compile(
    r"Compute\s+(-?\d+)\s*\+\s*(-?\d+)\s*\+\s*(-?\d+)",
    flags=re.IGNORECASE,
)


def result_path(cfg: ExperimentConfig) -> Path:
    """Return a collision-resistant path for one pilot cell."""
    revision = _clean_token(cfg.model_revision or "main")
    lr = _clean_token(f"{cfg.lr:.2e}")
    model = _clean_token(cfg.model_name.split("/")[-1])
    return (
        Path(cfg.output_dir)
        / "b_learnability"
        / model
        / revision
        / operator_name(cfg)
        / f"lr-{lr}"
        / f"seed{cfg.seed}.json"
    )


def _save_progress(path: Path, result: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(path)


def _edit_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, start=1):
        current = [i]
        for j, b in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (a != b),
                )
            )
        previous = current
    return previous[-1]


def digit_similarity(prediction: int | None, gold: int | None) -> float:
    """Normalized edit similarity between predicted and gold integer strings."""
    if prediction is None or gold is None:
        return 0.0
    pred = str(prediction)
    target = str(gold)
    width = max(len(pred), len(target), 1)
    return 1.0 - _edit_distance(pred, target) / width


def carry_count(prompt: str) -> int | None:
    """Count base-10 columns that propagate a carry when summing three addends."""
    match = _ADDENDS_RE.search(prompt)
    if match is None:
        return None
    values = [abs(int(value)) for value in match.groups()]
    carry = 0
    count = 0
    while any(values) or carry:
        total = carry + sum(value % 10 for value in values)
        carry = total // 10
        if carry:
            count += 1
        values = [value // 10 for value in values]
    return count


def _mean(values: Sequence[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def _bucket(rows: Sequence[Dict]) -> Dict:
    return {
        "n": len(rows),
        "exact_accuracy": _mean([float(row["exact"]) for row in rows]),
        "digit_similarity": _mean(
            [float(row["digit_similarity"]) for row in rows]
        ),
    }


def generation_metrics(
    wrapper,
    examples: Sequence[Tuple[str, str]],
    cfg: ExperimentConfig,
    *,
    keep_errors: int = 5,
) -> Dict:
    """Greedy answer metrics, including carry-stratified exact accuracy."""
    rows: List[Dict] = []
    errors: List[Dict] = []
    for prompt, gold_text in examples:
        generated = wrapper.generate(
            prompt,
            temperature=0.0,
            n=1,
            max_new_tokens=cfg.max_new_tokens,
        )
        completion = generated[0] if generated else ""
        prediction = _extract_answer(completion)
        gold = _extract_int(gold_text)
        exact = prediction == gold and gold is not None
        n_carries = carry_count(prompt)
        row = {
            "exact": exact,
            "digit_similarity": digit_similarity(prediction, gold),
            "parsed": prediction is not None,
            "carry_count": n_carries,
        }
        rows.append(row)
        if not exact and len(errors) < keep_errors:
            errors.append(
                {
                    "prompt": prompt,
                    "gold": gold,
                    "prediction": prediction,
                    "completion": completion[:300],
                    "carry_count": n_carries,
                }
            )

    no_carry = [row for row in rows if row["carry_count"] == 0]
    with_carry = [
        row
        for row in rows
        if row["carry_count"] is not None and row["carry_count"] > 0
    ]
    low_carry = [
        row
        for row in rows
        if row["carry_count"] is not None and row["carry_count"] <= 1
    ]
    high_carry = [
        row
        for row in rows
        if row["carry_count"] is not None and row["carry_count"] >= 2
    ]
    return {
        **_bucket(rows),
        "parsed_fraction": _mean([float(row["parsed"]) for row in rows]),
        "mean_carry_count": _mean(
            [
                float(row["carry_count"])
                for row in rows
                if row["carry_count"] is not None
            ]
        ),
        "no_carry": _bucket(no_carry),
        "with_carry": _bucket(with_carry),
        "low_carry": _bucket(low_carry),
        "high_carry": _bucket(high_carry),
        "errors": errors,
    }


def teacher_forced_metrics(
    model,
    tokenizer,
    examples: Sequence[Tuple[str, str]],
    cfg: ExperimentConfig,
) -> Dict:
    """Completion-token accuracy and NLL under gold-prefix teacher forcing."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("tokenizer must define pad_token_id or eos_token_id")

    def encode(prompt: str, completion: str):
        prompt_ids = tokenizer(prompt, add_special_tokens=True).input_ids
        completion_ids = tokenizer(
            completion, add_special_tokens=False
        ).input_ids
        eos_id = tokenizer.eos_token_id
        if (
            eos_id is not None
            and (not completion_ids or completion_ids[-1] != eos_id)
        ):
            completion_ids = completion_ids + [eos_id]
        input_ids = (prompt_ids + completion_ids)[: cfg.seq_len]
        labels = ([-100] * len(prompt_ids) + completion_ids)[: cfg.seq_len]
        return input_ids, labels

    correct = 0
    total = 0
    nll_sum = 0.0
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(examples), cfg.batch_size):
            encoded = [
                encode(*row)
                for row in examples[start : start + cfg.batch_size]
            ]
            max_len = max(len(ids) for ids, _ in encoded)
            input_ids, labels, attention = [], [], []
            for ids, target in encoded:
                padding = max_len - len(ids)
                input_ids.append(ids + [pad_id] * padding)
                labels.append(target + [-100] * padding)
                attention.append([1] * len(ids) + [0] * padding)
            ids_tensor = torch.tensor(input_ids, device=device)
            labels_tensor = torch.tensor(labels, device=device)
            attention_tensor = torch.tensor(attention, device=device)
            logits = model(
                input_ids=ids_tensor,
                attention_mask=attention_tensor,
            ).logits[:, :-1]
            shifted_labels = labels_tensor[:, 1:]
            keep = shifted_labels != -100
            if not keep.any():
                continue
            selected_logits = logits[keep].float()
            selected_labels = shifted_labels[keep]
            correct += int(
                (selected_logits.argmax(dim=-1) == selected_labels).sum()
            )
            total += int(selected_labels.numel())
            nll_sum += float(
                F.cross_entropy(
                    selected_logits,
                    selected_labels,
                    reduction="sum",
                )
            )
    return {
        "n_tokens": total,
        "token_accuracy": correct / total if total else float("nan"),
        "token_nll": nll_sum / total if total else float("nan"),
        "perplexity": math.exp(min(nll_sum / total, 30.0))
        if total
        else float("nan"),
    }


def evaluate_split(
    model,
    tokenizer,
    wrapper,
    generation_examples: Sequence[Tuple[str, str]],
    cfg: ExperimentConfig,
    *,
    teacher_examples: Sequence[Tuple[str, str]] | None = None,
) -> Dict:
    if teacher_examples is None:
        teacher_examples = generation_examples
    if len(generation_examples) != len(teacher_examples):
        raise ValueError(
            "generation and teacher-forced evaluation sets must be paired"
        )
    return {
        "n": len(generation_examples),
        "generation": generation_metrics(wrapper, generation_examples, cfg),
        "teacher_forced": teacher_forced_metrics(
            model, tokenizer, teacher_examples, cfg
        ),
    }


def _observe(
    *,
    step: int,
    model,
    tokenizer,
    wrapper,
    train_generation_examples: Sequence[Tuple[str, str]],
    train_teacher_examples: Sequence[Tuple[str, str]],
    heldout_generation_examples: Sequence[Tuple[str, str]],
    heldout_teacher_examples: Sequence[Tuple[str, str]],
    cfg: ExperimentConfig,
    training: Dict | None = None,
) -> Dict:
    row = {
        "step": step,
        "train": evaluate_split(
            model,
            tokenizer,
            wrapper,
            train_generation_examples,
            cfg,
            teacher_examples=train_teacher_examples,
        ),
        "heldout": evaluate_split(
            model,
            tokenizer,
            wrapper,
            heldout_generation_examples,
            cfg,
            teacher_examples=heldout_teacher_examples,
        ),
    }
    if training is not None:
        row["training"] = training
    logger.info(
        "B-only step=%d train_exact=%.3f heldout_exact=%.3f "
        "train_token=%.3f heldout_token=%.3f",
        step,
        row["train"]["generation"]["exact_accuracy"],
        row["heldout"]["generation"]["exact_accuracy"],
        row["train"]["teacher_forced"]["token_accuracy"],
        row["heldout"]["teacher_forced"]["token_accuracy"],
    )
    return row


def run_b_learnability(
    cfg: ExperimentConfig,
    *,
    force: bool = False,
) -> Dict:
    """Run one B-only operator cell and return its saved diagnostic."""
    if cfg.method != "sft":
        raise ValueError("B-only learnability pilot currently requires method=sft")
    out = result_path(cfg)
    if out.exists() and not force:
        existing = json.loads(out.read_text())
        if existing.get("status") == "complete":
            return existing

    kw = cfg.method_kwargs or {}
    eval_every = int(kw.get("bl_eval_every", 100))
    train_eval_n = int(kw.get("bl_train_eval_n", 64))
    heldout_eval_n = int(kw.get("bl_heldout_eval_n", 128))
    confirm_eval_n = int(kw.get("bl_confirm_eval_n", 512))
    success_threshold = float(kw.get("bl_success_threshold", 0.30))
    stop_on_success = bool(kw.get("bl_stop_on_success", True))
    heldout_seed_offset = int(kw.get("bl_heldout_seed_offset", 20_000))
    if min(eval_every, train_eval_n, heldout_eval_n, confirm_eval_n) <= 0:
        raise ValueError("B-only evaluation sizes and interval must be positive")

    started = time.time()
    _seed_everything(cfg.seed)
    task = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)
    heldout = load_task(
        cfg.task,
        n=max(heldout_eval_n, confirm_eval_n),
        seed=cfg.seed + heldout_seed_offset,
    )
    _, wrapper, model, tokenizer = build_models(
        cfg, separate_full_base=False
    )
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False

    result = {
        "status": "running",
        "passed": False,
        "config": cfg.to_dict(),
        "operator": operator_name(cfg),
        "trainable_params": int(
            sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            )
        ),
        "total_params": int(
            sum(parameter.numel() for parameter in model.parameters())
        ),
        "protocol": {
            "eval_every": eval_every,
            "train_eval_n": train_eval_n,
            "heldout_eval_n": heldout_eval_n,
            "confirm_eval_n": confirm_eval_n,
            "success_threshold": success_threshold,
            "stop_on_success": stop_on_success,
            "heldout_seed_offset": heldout_seed_offset,
            "answer_extraction": "first_explicit_answer_else_last_integer",
            "supervise_eos": True,
        },
        "observations": [],
        "confirmation": None,
    }
    _save_progress(out, result)

    train_generation_examples = task.eval_examples[:train_eval_n]
    train_teacher_examples = task.sft_examples[:train_eval_n]
    heldout_generation_examples = heldout.eval_examples[:heldout_eval_n]
    heldout_teacher_examples = heldout.sft_examples[:heldout_eval_n]
    confirmation_generation_examples = heldout.eval_examples[:confirm_eval_n]
    confirmation_teacher_examples = heldout.sft_examples[:confirm_eval_n]
    result["observations"].append(
        _observe(
            step=0,
            model=model,
            tokenizer=tokenizer,
            wrapper=wrapper,
            train_generation_examples=train_generation_examples,
            train_teacher_examples=train_teacher_examples,
            heldout_generation_examples=heldout_generation_examples,
            heldout_teacher_examples=heldout_teacher_examples,
            cfg=cfg,
        )
    )
    _save_progress(out, result)

    session = SFTSession(
        model,
        tokenizer,
        task,
        cfg,
        seed=cfg.seed + 10_000,
        optimizer_kwargs=_optimizer_kwargs(cfg),
    )
    done = 0
    while done < cfg.n_train_steps:
        chunk = min(eval_every, cfg.n_train_steps - done)
        training = session.train(chunk)
        done += chunk
        observation = _observe(
            step=done,
            model=model,
            tokenizer=tokenizer,
            wrapper=wrapper,
            train_generation_examples=train_generation_examples,
            train_teacher_examples=train_teacher_examples,
            heldout_generation_examples=heldout_generation_examples,
            heldout_teacher_examples=heldout_teacher_examples,
            cfg=cfg,
            training=training,
        )
        result["observations"].append(observation)
        _save_progress(out, result)

        if (
            observation["heldout"]["generation"]["exact_accuracy"]
            >= success_threshold
        ):
            confirmation = evaluate_split(
                model,
                tokenizer,
                wrapper,
                confirmation_generation_examples,
                cfg,
                teacher_examples=confirmation_teacher_examples,
            )
            result["confirmation"] = {
                "step": done,
                **confirmation,
            }
            result["passed"] = (
                confirmation["generation"]["exact_accuracy"]
                >= success_threshold
            )
            _save_progress(out, result)
            logger.info(
                "B-only confirmation step=%d exact=%.3f threshold=%.3f "
                "passed=%s",
                done,
                confirmation["generation"]["exact_accuracy"],
                success_threshold,
                result["passed"],
            )
            if result["passed"] and stop_on_success:
                break

    if (
        result["confirmation"] is None
        or result["confirmation"]["step"] != done
    ):
        confirmation = evaluate_split(
            model,
            tokenizer,
            wrapper,
            confirmation_generation_examples,
            cfg,
            teacher_examples=confirmation_teacher_examples,
        )
        result["confirmation"] = {"step": done, **confirmation}
        result["passed"] = (
            confirmation["generation"]["exact_accuracy"]
            >= success_threshold
        )

    result["steps"] = done
    result["status"] = "complete"
    result["wall_time_sec"] = time.time() - started
    _save_progress(out, result)
    return result
