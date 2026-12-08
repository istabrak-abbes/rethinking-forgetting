"""The canonical continual-learning text-classification benchmark
(LAMOL / LFPT5 / O-LoRA: AG News, DBpedia, Yahoo, Yelp, Amazon -- Zhang et al. 2015).

Chosen deliberately to avoid floor effects: chance is 7-25% and even small base
models reach 80-95%, so there is large, *measurable* headroom to forget -- unlike
MMLU (≈chance at 1-3B) or GSM8K (positive transfer). Narrow single-label outputs
sit far from general abilities, which is exactly where forgetting is largest.

Each dataset is registered BOTH as a new task (SFT target + exact-label verifier
reward for GRPO) and as a closed-set MC probe (above-chance by construction).
"""

from __future__ import annotations

import random
from typing import Callable, List, Tuple

from ..registry import Registry  # noqa: F401  (kept for symmetry)
from .probes import PROBES, ProbeItem
from .tasks import TASKS, NewTask

# (hf_path, hf_config, split, text_fields, label_field, label_names)
_DATASETS = {
    "ag_news": ("ag_news", None, "test", ("text",), "label",
                ["World", "Sports", "Business", "Technology"]),
    "dbpedia": ("dbpedia_14", None, "test", ("title", "content"), "label",
                ["Company", "School", "Artist", "Athlete", "Politician",
                 "Transportation", "Building", "Nature", "Village", "Animal",
                 "Plant", "Album", "Film", "Book"]),
    "yahoo": ("yahoo_answers_topics", None, "test",
              ("question_title", "question_content", "best_answer"), "topic",
              ["Society", "Science", "Health", "Education", "Computers",
               "Sports", "Business", "Entertainment", "Family", "Politics"]),
    "yelp": ("yelp_review_full", None, "test", ("text",), "label",
             ["terrible", "bad", "okay", "good", "great"]),
    "amazon": ("amazon_polarity", None, "test", ("title", "content"), "label",
               ["negative", "positive"]),
}


def _try_hf(path, config, split):
    try:
        from datasets import load_dataset

        return load_dataset(path, config, split=split) if config else \
            load_dataset(path, split=split)
    except Exception:
        return None


def _prompt(text: str, names: List[str]) -> str:
    opts = ", ".join(names)
    return (f"Classify the following text into one of these categories: {opts}.\n"
            f"Text: {text.strip()[:1200]}\nCategory:")


def _label_verifier(correct: str, names: List[str]) -> Callable[[str], bool]:
    correct_l = correct.lower()

    def _v(gen: str) -> bool:
        g = gen.strip().lower()
        # first category name that appears wins; correct must be the first hit
        hits = [(g.find(n.lower()), n) for n in names if n.lower() in g]
        hits = [(pos, n) for pos, n in hits if pos >= 0]
        if not hits:
            return False
        return min(hits)[1].lower() == correct_l

    return _v


def _rows(name: str, n: int, seed: int):
    path, cfg, split, fields, lab, names = _DATASETS[name]
    ds = _try_hf(path, cfg, split)
    rng = random.Random(seed)
    if ds is None:
        return None, names
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    out = []
    for i in idx:
        row = ds[i]
        text = " ".join(str(row[f]) for f in fields if row.get(f))
        out.append((text, int(row[lab])))
    return out, names


def _make_task_loader(name: str):
    def _load(n: int, seed: int) -> NewTask:
        rows, names = _rows(name, n, seed)
        if rows is None:  # offline fallback: tiny synthetic label task
            from .tasks import _synthetic_math
            return _synthetic_math(n, seed)
        sft, prompts, evals = [], [], []
        for text, lab in rows:
            p = _prompt(text, names)
            sft.append((p, " " + names[lab]))
            prompts.append(p)
            evals.append((p, names[lab]))
        gold = {p: g for p, g in evals}

        def reward(prompt: str, completion: str) -> float:
            g = gold.get(prompt)
            return float(_label_verifier(g, names)(completion)) if g else 0.0

        return NewTask(name=name, sft_examples=sft, rl_prompts=prompts,
                       reward=reward, eval_examples=evals)
    return _load


def _make_probe_loader(name: str):
    def _load(n: int, seed: int) -> List[ProbeItem]:
        rows, names = _rows(name, n, seed + 13)  # disjoint sample from the task
        if rows is None:
            from .probes import _synthetic_mc
            return _synthetic_mc(n, seed, tag=name)
        items = []
        for text, lab in rows:
            items.append(ProbeItem(
                prompt=_prompt(text, names),
                choices=[" " + nm for nm in names],
                answer_idx=lab,
                apply_chat=True,
                open_extract=None,  # multi-token label; closed-set / verifier path
                verifier=_label_verifier(names[lab], names),
                meta={"probe": f"cls_{name}"},
            ))
        return items
    return _load


for _name in _DATASETS:
    TASKS.register(_name, _make_task_loader(_name))
    PROBES.register(f"cls_{_name}", _make_probe_loader(_name))
