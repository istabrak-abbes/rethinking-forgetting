"""Format-collapse controls from the saved randomized post-interference checkpoint.

The withheld-restorer result (D restores acquired A while withheld B stays near
zero) is compatible with two readings: the restorative update re-opens a
collapsed QA interface behind which acquired content survived, or any gradient
perturbation shallowly inverts the interference update. This module separates
those readings with three zero-training-cost and three cheap-training probes,
all run from the SAME saved ``realknow_interaction_postB`` checkpoint and split
as the factorial/transfer analyses, so every number is directly comparable to
the acquired-restorer (C) and withheld-restorer (D) rows.

  1. Prompt-side rescue (no weight update): evaluate targets A and B under
     evaluation-side operators only -- canonical greedy, canonical best-of-16,
     instruction and bare rewordings, and 4-shot prompting with generic
     exemplars, acquired-C exemplars, or withheld-D exemplars. If prompting
     alone restores A far above its post-interference greedy floor while B
     stays near zero, interface collapse is demonstrated without any training,
     and the A-vs-B contrast becomes an update-free retained-content measure.
  2. Adapter scaling (no weight update): scale every ``lora_B`` tensor by
     s in {0.75, 0.5, 0.25, 0.0} and read A/B greedy recall. The single LoRA
     adapter carries phase-A acquisition AND interference, so s=0 must return
     the base model (A ~ B ~ 0 by construction -- a sanity anchor); if some
     partial shrinkage restores A >> B, the interference is a shallow,
     magnitude-invertible overshoot along the same directions.
  3. Content-free restudy arms (k microbatches, standard restudy recipe,
     fresh optimizer per budget, independent budgets):
       - ``withheld_true_D``      : D as-is (true unseen QA; replicates the
                                    transfer run's D row for in-run anchoring),
       - ``withheld_deranged_D``  : the same D questions with rotationally
                                    deranged answers (perfect QA surface,
                                    false bindings -- format + falsehood),
       - ``nonsense``             : template pseudo-questions with pseudo-word
                                    answers (format with no content at all).
     If nonsense/deranged restudy restores A nearly as well as true D, the
     shared restorative component is format re-opening and needs no factual
     content; if not, the restorative update requires true QA content, which
     is a stronger claim than the paper currently makes. Either way A-vs-B
     stays the content readout.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .config import ExperimentConfig
from .data.realknow import (
    SYNTAX_PROMPT_FNS,
    build_prompted_qa_task,
    build_qa_task,
)
from .facts_memory import _eval_open, _train
from .pipeline import _seed_everything, build_models
from .realknow_memory import build_realknow_split
from . import checkpoint as ckpt

logger = logging.getLogger("recoverable_forgetting.format_control")

# Fixed generic exemplars: real facts, but disjoint from the SQuAD pool and
# identical across seeds, so the few-shot prefix carries QA format and no
# information about any target item.
FEWSHOT_GENERIC: Tuple[Tuple[str, str], ...] = (
    ("What is the capital of France?", "Paris"),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare"),
    ("What is the chemical symbol for gold?", "Au"),
    ("How many days are there in a week?", "seven"),
)

_SYLLABLES = ("bla", "trom", "quil", "ver", "sna", "plo", "gri", "mek", "dro",
              "fam", "zil", "cor", "wex", "tup", "lorn", "bez", "vint", "sha")

_NONSENSE_TEMPLATES = (
    "What is the {a} of the {b}?",
    "Who discovered the {a} near the {b}?",
    "Which {a} governs the {b}?",
    "When did the {a} first reach the {b}?",
    "Where is the {a} of the {b} located?",
)


def _pseudo_word(rng: random.Random) -> str:
    return "".join(rng.choice(_SYLLABLES) for _ in range(rng.randint(2, 3)))


def build_nonsense_items(seed: int, n: int) -> List[Dict]:
    """Deterministic pseudo-QA items: canonical surface, zero real content."""
    rng = random.Random(seed + 77003)
    items = []
    for i in range(n):
        q = rng.choice(_NONSENSE_TEMPLATES).format(
            a=_pseudo_word(rng), b=_pseudo_word(rng))
        a = " ".join(_pseudo_word(rng) for _ in range(rng.randint(1, 2)))
        items.append({"id": f"nonsense{i}", "question": q, "answers": [a]})
    return items


def derange_answers(items: Sequence[Dict]) -> List[Dict]:
    """Rotate primary answers by one position: real surfaces, false bindings.

    Rotation guarantees no item keeps its own answer (up to duplicate answer
    strings, which SQuAD short answers make rare); only the primary gold is
    kept so the false binding is unambiguous.
    """
    n = len(items)
    out = []
    for i, it in enumerate(items):
        false_answer = str(items[(i + 1) % n]["answers"][0])
        out.append({"id": f"{it['id']}__deranged",
                    "question": str(it["question"]),
                    "answers": [false_answer]})
    return out


def fewshot_prompt_fn(exemplars: Sequence[Tuple[str, str]]):
    prefix = "\n".join(f"Q: {q.strip()} A: {a.strip()}" for q, a in exemplars)

    def fn(question: str) -> str:
        return f"{prefix}\nQ: {question.strip()} A:"

    return fn


def format_control_result_path(cfg: ExperimentConfig) -> Path:
    model = cfg.model_name.split("/")[-1].lower()
    return (Path(cfg.output_dir) / "realknow_format_control" /
            f"{model}__realknow_format_control_seed{cfg.seed}.json")


def run_realknow_format_control(cfg: ExperimentConfig, force: bool = False) -> Dict:
    out_path = format_control_result_path(cfg)
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    kw = cfg.method_kwargs or {}
    if str(kw.get("rk_design")) != "randomized_interaction":
        raise ValueError("realknow-format-control requires rk_design=randomized_interaction")
    t0 = time.time()
    _seed_everything(cfg.seed)
    budgets = [int(k) for k in kw.get("rk_format_budgets", [2, 8, 32])]
    scales = [float(s) for s in kw.get("rk_adapter_scales", [0.75, 0.5, 0.25, 0.0])]
    set_size = int(kw.get("rk_transfer_set_size", 75))
    n_shots = int(kw.get("rk_fewshot_n", 4))
    post_b_samples = int(kw.get("cm_post_b_samples", 16))

    base, ft, trainable, tokenizer = build_models(cfg)
    split = build_realknow_split(base, cfg, tokenizer)
    acquired, withheld = split["acquired"], split["novice"]
    acquired_restorers = split.get("disjoint_known") or []
    if (len(acquired) < set_size or len(withheld) < 2 * set_size
            or len(acquired_restorers) < set_size):
        raise RuntimeError(
            "format control needs |A|>=n, |B|>=2n, |C|>=n; got "
            f"{len(acquired)}, {len(withheld)}, {len(acquired_restorers)} for n={set_size}")

    # Identical subsets to run_realknow_transfer, so rows line up with C and D.
    items_a = acquired[:set_size]
    items_b = withheld[:set_size]
    items_c = acquired_restorers[:set_size]
    items_d = withheld[set_size:2 * set_size]
    task_a = build_qa_task("fc_A_acquired_target", items_a)
    task_b = build_qa_task("fc_B_withheld_target", items_b)

    post_b_dir = ckpt.ckpt_dir(cfg, "realknow_interaction_postB")
    if not ckpt.has_checkpoint(post_b_dir):
        raise RuntimeError(f"missing shared post-interference checkpoint: {post_b_dir}")
    if not ckpt.load_into(trainable, post_b_dir):
        raise RuntimeError(f"could not load checkpoint: {post_b_dir}")

    # ------------------------------------------------------------------
    # Part 1: prompt-side rescue -- evaluation-side operators only.
    # ------------------------------------------------------------------
    rng = random.Random(cfg.seed + 4242)
    exemplars_c = [(str(it["question"]), str(it["answers"][0]))
                   for it in rng.sample(list(items_c), n_shots)]
    exemplars_d = [(str(it["question"]), str(it["answers"][0]))
                   for it in rng.sample(list(items_d), n_shots)]

    ops: Dict[str, Tuple] = {
        # name -> (prompt_fn or None for canonical, n_best)
        "canonical": (None, post_b_samples),
        "instruction": (SYNTAX_PROMPT_FNS["instruction"], 1),
        "bare": (SYNTAX_PROMPT_FNS["bare"], 1),
        "fewshot_generic": (fewshot_prompt_fn(FEWSHOT_GENERIC), 1),
        "fewshot_acquired_C": (fewshot_prompt_fn(exemplars_c), 1),
        "fewshot_withheld_D": (fewshot_prompt_fn(exemplars_d), 1),
    }
    prompt_ops: Dict[str, Dict] = {}
    for name, (prompt_fn, n_best) in ops.items():
        if prompt_fn is None:
            ta, tb = task_a, task_b
        else:
            ta = build_prompted_qa_task(f"fc_A_{name}", items_a, prompt_fn)
            tb = build_prompted_qa_task(f"fc_B_{name}", items_b, prompt_fn)
        res_a = _eval_open(ft, ta, cfg, n_best=n_best)
        res_b = _eval_open(ft, tb, cfg, n_best=n_best)
        prompt_ops[name] = {"acquired_A": res_a, "withheld_B": res_b}
        logger.info("[format-control] op %-18s A=%.3f B=%.3f%s", name,
                    res_a["greedy"], res_b["greedy"],
                    f" reach@{n_best} A={res_a.get('reach'):.3f} "
                    f"B={res_b.get('reach'):.3f}" if n_best > 1 else "")

    # ------------------------------------------------------------------
    # Part 2: adapter shrinkage -- no training, scale lora_B by s.
    # The one adapter carries phase-A acquisition AND interference, so s=0
    # is the base model and must send both sets to ~0 (sanity anchor).
    # ------------------------------------------------------------------
    import torch

    adapter_scaling = []
    for s in scales:
        if not ckpt.load_into(trainable, post_b_dir):
            raise RuntimeError(f"could not reload checkpoint: {post_b_dir}")
        n_scaled = 0
        with torch.no_grad():
            for pname, p in trainable.named_parameters():
                if "lora_B" in pname:
                    p.mul_(s)
                    n_scaled += 1
        if n_scaled == 0:
            raise RuntimeError("adapter scaling found no lora_B tensors")
        a = _eval_open(ft, task_a, cfg)["greedy"]
        b = _eval_open(ft, task_b, cfg)["greedy"]
        adapter_scaling.append({"scale": s, "n_scaled_tensors": n_scaled,
                                "acquired_A": a, "withheld_B": b, "gap": a - b})
        logger.info("[format-control] adapter scale %.2f A=%.3f B=%.3f",
                    s, a, b)

    # ------------------------------------------------------------------
    # Part 3: content-free restudy arms (standard restudy recipe).
    # ------------------------------------------------------------------
    nonsense_items = build_nonsense_items(cfg.seed, set_size)
    deranged_items = derange_answers(items_d)
    arms = {
        "withheld_true_D": build_qa_task("fc_D_true", items_d),
        "withheld_deranged_D": build_qa_task("fc_D_deranged", deranged_items),
        "nonsense": build_qa_task("fc_nonsense", nonsense_items),
    }
    restudy_lr = kw.get("cm_restudy_lr")
    restudy_cfg = dataclasses.replace(cfg, lr=float(restudy_lr)) if restudy_lr else cfg
    curve = []
    for arm_name, train_task in arms.items():
        for k in budgets:
            if not ckpt.load_into(trainable, post_b_dir):
                raise RuntimeError(f"could not reload checkpoint: {post_b_dir}")
            tm = _train(trainable, tokenizer, train_task, restudy_cfg, k,
                        cfg.seed + k)
            a = _eval_open(ft, task_a, cfg)["greedy"]
            b = _eval_open(ft, task_b, cfg)["greedy"]
            own = _eval_open(ft, train_task, cfg)["greedy"]
            curve.append({"arm": arm_name, "k": k, "steps": k,
                          "acquired_A": a, "withheld_B": b, "gap": a - b,
                          "restorer_recall_own_format": own,
                          "final_sft_loss": tm.get("final_loss")})
            logger.info("[format-control] arm %-20s k=%-3d A=%.3f B=%.3f "
                        "own=%.3f", arm_name, k, a, b, own)

    result: Dict = {
        "config": cfg.to_dict(),
        "design": "format_control",
        "dataset": "squad_v2_closedbook",
        "source_checkpoint": str(post_b_dir),
        "split": {
            "A_acquired_target": len(items_a),
            "B_withheld_target": len(items_b),
            "item_ids": {
                "A": [str(x["id"]) for x in items_a],
                "B": [str(x["id"]) for x in items_b],
                "C_exemplars": [q for q, _ in exemplars_c],
                "D_exemplars": [q for q, _ in exemplars_d],
            },
        },
        "prompt_ops": prompt_ops,
        "adapter_scaling": adapter_scaling,
        "restudy": curve,
        "nonsense_items": nonsense_items,
        "deranged_examples": deranged_items[:5],
        "wall_time_sec": time.time() - t0,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("REALKNOW FORMAT CONTROL done -> %s", out_path)
    return result
