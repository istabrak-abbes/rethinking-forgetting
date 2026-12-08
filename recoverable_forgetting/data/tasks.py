"""New-task corpora to fine-tune on (proposal Section 5 "new task" axis).

A ``NewTask`` provides:
  * ``sft_examples``  -- (prompt, completion) pairs for supervised fine-tuning
  * ``rl_prompts``    -- prompts for on-policy RL rollouts
  * ``reward``        -- a verifier reward(prompt, completion) -> float in [0,1]
  * ``accuracy``      -- new-task accuracy used for matched-plasticity stopping

The verifier reward is what makes GRPO on-policy and bounded (mean-zero
advantage); SFT instead uses the hard target, the source of the permanent
floor.  Add tasks by registering a loader.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from ..registry import Registry

TASKS: Registry = Registry("tasks")


@dataclass
class NewTask:
    name: str
    sft_examples: List[Tuple[str, str]]            # (prompt, completion)
    rl_prompts: List[str]
    reward: Callable[[str, str], float]            # (prompt, completion) -> [0,1]
    eval_examples: List[Tuple[str, str]]           # (prompt, gold) for accuracy
    # Answer type. "match" = discrete answer (letter/number/label) where the
    # recovery decomposition (best-of-N eviction, Forget@k) is well-defined.
    # "rouge"/"editsim" = free-form generation with a continuous reward, for
    # which "support eviction" is ill-defined -> excluded from recovery.
    metric: str = "match"

    @property
    def free_form(self) -> bool:
        return self.metric in ("rouge", "editsim")

    def accuracy_of(self, completion: str, gold: str) -> float:
        return self.reward("", completion) if not gold else float(
            _extract_answer(completion) == _extract_int(gold)
        )


def load_task(name: str, n: int, seed: int = 42) -> NewTask:
    return TASKS.build(name, n=n, seed=seed)


def _try_hf(path: str, *args, **kwargs):
    try:
        from datasets import load_dataset

        return load_dataset(path, *args, **kwargs)
    except Exception:
        return None


def _extract_int(text: str) -> Optional[int]:
    m = re.findall(r"-?\d+", text.replace(",", ""))
    return int(m[-1]) if m else None


def _extract_answer(text: str) -> Optional[int]:
    """Extract the first explicit final answer, falling back to the last int.

    Autoregressive models can continue after a correct ``Answer:`` field when
    they have not learned to emit EOS. Taking the final integer in that
    continuation incorrectly marks an otherwise correct solution as wrong.
    """
    marked = re.search(
        r"\bAnswer\s*:\s*(-?\d[\d,]*)",
        text,
        flags=re.IGNORECASE,
    )
    if marked is not None:
        return int(marked.group(1).replace(",", ""))
    return _extract_int(text)


# --------------------------------------------------------------------------
@TASKS.register("gsm8k")
def _gsm8k(n: int, seed: int) -> NewTask:
    ds = _try_hf("openai/gsm8k", "main", split="train")
    rng = random.Random(seed)
    if ds is None:
        return _synthetic_math(n, seed)

    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    sft, prompts, evals = [], [], []
    for i in idx:
        row = ds[i]
        q = f"Q: {row['question']}\nA:"
        gold = row["answer"]
        sft.append((q, " " + gold))
        prompts.append(q)
        evals.append((q, gold.split("####")[-1].strip()))

    return _finalise("gsm8k", sft, prompts, evals)


@TASKS.register("synthetic_math")
def _synthetic_math_task(n: int, seed: int) -> NewTask:
    return _synthetic_math(n, seed)


def _synthetic_math(n: int, seed: int) -> NewTask:
    """Offline new task: multi-digit addition with a chain-of-thought target.

    Deliberately overlaps the ``arithmetic`` probe's *format* but not its
    content, so SFT on it can evict the probe ability (the phenomenon we
    measure) while a verifier reward keeps GRPO on-policy.
    """
    rng = random.Random(seed + 101)
    sft, prompts, evals = [], [], []
    for _ in range(n):
        a, b, c = (rng.randint(100, 999) for _ in range(3))
        ans = a + b + c
        q = f"Q: Compute {a} + {b} + {c}.\nA:"
        cot = f" Step 1: {a}+{b}={a+b}. Step 2: {a+b}+{c}={ans}. Answer: {ans}"
        sft.append((q, cot))
        prompts.append(q)
        evals.append((q, str(ans)))
    return _finalise("synthetic_math", sft, prompts, evals)


# --------------------------------------------------------------------------
def _finalise(name, sft, prompts, evals) -> NewTask:
    """Attach the shared exact-match verifier reward keyed on each prompt."""
    gold_by_prompt = {p: g for p, g in evals}

    def reward(prompt: str, completion: str) -> float:
        gold = gold_by_prompt.get(prompt)
        if gold is None:
            return 0.0
        return float(_extract_answer(completion) == _extract_int(gold))

    return NewTask(
        name=name,
        sft_examples=sft,
        rl_prompts=prompts,
        reward=reward,
        eval_examples=evals,
    )
