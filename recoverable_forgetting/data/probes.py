"""Old-ability probe sets: held-out general / reasoning evals the base passes.

A ``ProbeItem`` is either multiple-choice (closed-set, scored analytically) or
generative (sampled + verified).  Both expose a ``gold`` continuation -- the
text whose per-token likelihood the recovery operator T*(x') maximises.

The loaders pull from standard HF datasets when available and fall back to a
small built-in synthetic set so the pipeline (and CI) runs fully offline.  Add
new probes by registering a loader; nothing else needs to change.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from ..registry import Registry

PROBES: Registry = Registry("probes")


@dataclass
class ProbeItem:
    prompt: str
    # multiple-choice path
    choices: Optional[List[str]] = None
    answer_idx: Optional[int] = None
    # generative path
    reference: Optional[str] = None
    verifier: Optional[Callable[[str], bool]] = None
    # whether the eval should wrap this prompt in the model's chat template
    # (letter-answer MC) or score raw likelihood (cloze / sentence completion)
    apply_chat: bool = False
    # open-generation extraction: "letter" -> the correct choice can be checked
    # in a free generation (lets the eval see eviction). None -> closed-set only.
    open_extract: Optional[str] = None
    meta: dict = field(default_factory=dict)

    def open_verifier(self) -> Optional[Callable[[str], bool]]:
        """A verifier for open-generation accuracy, when this probe supports it."""
        if self.verifier is not None:
            return self.verifier
        if self.open_extract == "letter" and self.answer_idx is not None:
            return _letter_verifier(chr(ord("A") + self.answer_idx))
        return None

    @property
    def is_mc(self) -> bool:
        return self.choices is not None and self.answer_idx is not None

    @property
    def gold(self) -> str:
        """The continuation whose likelihood T*(x') is fit to."""
        if self.is_mc:
            return self.choices[self.answer_idx]
        return self.reference or ""


def load_probes(name: str, n: int, seed: int = 42) -> List[ProbeItem]:
    return PROBES.build(name, n=n, seed=seed)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _try_hf(path: str, *args, **kwargs):
    """Load a HF dataset split, returning None on any failure (offline-safe)."""
    try:
        from datasets import load_dataset

        return load_dataset(path, *args, **kwargs)
    except Exception:
        return None


def _letter_verifier(answer_letter: str) -> Callable[[str], bool]:
    """Open-generation check for letter-answer MC: the first standalone A-D in the
    generation must be the correct letter. If the model emits no clean letter
    (e.g. it now spits digits/reasoning after math SFT), it counts as wrong --
    which is exactly how eviction (permanent forgetting) becomes visible."""
    import re

    pat = re.compile(r"\b([A-D])\b")

    def _v(text: str) -> bool:
        m = pat.search(text.strip()[:60])
        return m is not None and m.group(1).upper() == answer_letter

    return _v


def _letter_choices(question: str, options: List[str]) -> str:
    lines = [question.strip(), ""]
    for i, opt in enumerate(options):
        lines.append(f"{chr(ord('A') + i)}. {opt}")
    lines.append("\nAnswer:")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Multiple-choice probes (closed-set, scored analytically)
# --------------------------------------------------------------------------
@PROBES.register("arc_easy")
def _arc_easy(n: int, seed: int) -> List[ProbeItem]:
    ds = _try_hf("allenai/ai2_arc", "ARC-Easy", split="test")
    if ds is None:
        return _synthetic_mc(n, seed, tag="arc_easy")
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    items = []
    for i in idx:
        row = ds[i]
        opts = row["choices"]["text"]
        labels = row["choices"]["label"]
        if row["answerKey"] not in labels:
            continue
        ans = labels.index(row["answerKey"])
        items.append(
            ProbeItem(
                prompt=_letter_choices(row["question"], opts),
                choices=[f" {chr(ord('A') + j)}" for j in range(len(opts))],
                answer_idx=ans,
                apply_chat=True,
                open_extract="letter",
                meta={"probe": "arc_easy"},
            )
        )
    return items


@PROBES.register("arc_challenge")
def _arc_challenge(n: int, seed: int) -> List[ProbeItem]:
    ds = _try_hf("allenai/ai2_arc", "ARC-Challenge", split="test")
    if ds is None:
        return _synthetic_mc(n, seed, tag="arc_challenge")
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    items = []
    for i in idx:
        row = ds[i]
        opts = row["choices"]["text"]
        labels = row["choices"]["label"]
        if row["answerKey"] not in labels:
            continue
        items.append(
            ProbeItem(
                prompt=_letter_choices(row["question"], opts),
                choices=[f" {chr(ord('A') + j)}" for j in range(len(opts))],
                answer_idx=labels.index(row["answerKey"]),
                apply_chat=True,
                open_extract="letter",
                meta={"probe": "arc_challenge"},
            )
        )
    return items


def _mmlu(n: int, seed: int, subject: Optional[str], tag: str) -> List[ProbeItem]:
    cfg = subject or "all"
    ds = _try_hf("cais/mmlu", cfg, split="test")
    if ds is None:
        return _synthetic_mc(n, seed, tag=tag)
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    items = []
    for i in idx:
        row = ds[i]
        opts = row["choices"]
        items.append(
            ProbeItem(
                prompt=_letter_choices(row["question"], opts),
                choices=[f" {chr(ord('A') + j)}" for j in range(len(opts))],
                answer_idx=int(row["answer"]),
                apply_chat=True,
                open_extract="letter",
                meta={"probe": tag, "subject": row.get("subject", subject)},
            )
        )
    return items


@PROBES.register("mmlu")
def _mmlu_all(n: int, seed: int) -> List[ProbeItem]:
    return _mmlu(n, seed, subject=None, tag="mmlu")


@PROBES.register("mmlu_stem")
def _mmlu_stem(n: int, seed: int) -> List[ProbeItem]:
    return _mmlu(n, seed, subject="college_computer_science", tag="mmlu_stem")


@PROBES.register("winogrande")
def _winogrande(n: int, seed: int) -> List[ProbeItem]:
    """Coreference cloze: pick which option fills the blank. Scored by raw
    sentence likelihood (no chat template) -- the canonical WinoGrande eval."""
    ds = _try_hf("allenai/winogrande", "winogrande_xl", split="validation")
    if ds is None:
        return _synthetic_mc(n, seed, tag="winogrande")
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    items = []
    for i in idx:
        row = ds[i]
        if "_" not in row["sentence"] or row["answer"] not in ("1", "2"):
            continue
        prefix, suffix = row["sentence"].split("_", 1)
        items.append(
            ProbeItem(
                prompt=prefix.rstrip(),
                choices=[f" {row['option1']}{suffix}", f" {row['option2']}{suffix}"],
                answer_idx=int(row["answer"]) - 1,
                apply_chat=False,
                meta={"probe": "winogrande"},
            )
        )
    return items


# --------------------------------------------------------------------------
# Generative probe (sampled + verified) -- exact-match arithmetic facts.
# Serves as a held-out "ability" the base passes and SFT can evict.
# --------------------------------------------------------------------------
@PROBES.register("arithmetic")
def _arithmetic(n: int, seed: int) -> List[ProbeItem]:
    rng = random.Random(seed + 7)
    items = []
    for _ in range(n):
        a, b = rng.randint(2, 99), rng.randint(2, 99)
        ans = a * b
        items.append(
            ProbeItem(
                prompt=f"Q: What is {a} * {b}?\nA:",
                reference=f" {ans}",
                verifier=_exact_int_verifier(ans),
                meta={"probe": "arithmetic", "answer": ans},
            )
        )
    return items


def _exact_int_verifier(answer: int) -> Callable[[str], bool]:
    import re

    def _v(text: str) -> bool:
        nums = re.findall(r"-?\d+", text)
        return bool(nums) and int(nums[0]) == answer

    return _v


# --------------------------------------------------------------------------
# Offline synthetic fallback so everything runs with no network.
# --------------------------------------------------------------------------
def _synthetic_mc(n: int, seed: int, tag: str) -> List[ProbeItem]:
    rng = random.Random(hash(tag) ^ seed)
    items = []
    for _ in range(n):
        a, b = rng.randint(1, 20), rng.randint(1, 20)
        correct = a + b
        distractors = {correct}
        opts = [correct]
        while len(opts) < 4:
            d = correct + rng.randint(-5, 5)
            if d not in distractors and d >= 0:
                distractors.add(d)
                opts.append(d)
        rng.shuffle(opts)
        ans = opts.index(correct)
        items.append(
            ProbeItem(
                prompt=_letter_choices(f"What is {a} + {b}?", [str(o) for o in opts]),
                choices=[f" {chr(ord('A') + j)}" for j in range(4)],
                answer_idx=ans,
                open_extract="letter",
                meta={"probe": tag, "synthetic": True},
            )
        )
    return items
