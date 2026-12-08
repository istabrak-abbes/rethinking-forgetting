"""TRACE benchmark (Wang et al. 2023) as new-task corpora for the sequential
continual-learning protocol.

Data downloaded from the official TRACE Google-Drive release into
``data/trace_raw/TRACE-Benchmark/`` (8 tasks: C-STANCE, FOMC, MeetingBank, Py150,
ScienceQA, NumGLUE-cm, NumGLUE-ds, 20Minuten). Each task registers as a NewTask
with its native metric as the verifier reward:
  letter  (C-STANCE, FOMC, ScienceQA)   -> first A-E letter exact match
  number  (NumGLUE-cm, NumGLUE-ds)        -> extracted-number exact match
  rouge   (MeetingBank, 20Minuten)        -> ROUGE-L
  editsim (Py150)                         -> normalised edit similarity
"""

from __future__ import annotations

import glob
import json
import os
import random
import re
from typing import Callable, List, Tuple

from ..registry import Registry  # noqa: F401
from .tasks import TASKS, NewTask

_ROOT = os.environ.get(
    "TRACE_ROOT",
    "/network/scratch/i/istabrak.abbes/rethink_forgetting/data/trace_raw/TRACE-Benchmark")

# task -> (dir name, metric)
_TASKS = {
    "trace_cstance":     ("C-STANCE", "letter"),
    "trace_fomc":        ("FOMC", "letter"),
    "trace_scienceqa":   ("ScienceQA", "letter"),
    "trace_numglue_cm":  ("NumGLUE-cm", "number"),
    "trace_numglue_ds":  ("NumGLUE-ds", "number"),
    "trace_meetingbank": ("MeetingBank", "rouge"),
    "trace_20minuten":   ("20Minuten", "rouge"),
    "trace_py150":       ("Py150", "editsim"),
}
# standard TRACE order
TRACE_SEQUENCE = ["trace_cstance", "trace_fomc", "trace_meetingbank", "trace_py150",
                  "trace_scienceqa", "trace_numglue_cm", "trace_numglue_ds", "trace_20minuten"]


def _find(dirname: str, split: str):
    for sz in ["LLM-CL-Benchmark_5000", "LLM-CL-Benchmark_Reasoning",
               "LLM-CL-Benchmark_1000", "LLM-CL-Benchmark_500"]:
        p = os.path.join(_ROOT, sz, dirname, f"{split}.json")
        if os.path.exists(p):
            return p
    hits = glob.glob(os.path.join(_ROOT, "*", dirname, f"{split}.json"))
    return hits[0] if hits else None


def _load_json(dirname, split):
    p = _find(dirname, split)
    return json.load(open(p)) if p else []


# ---- metric / verifier factories -----------------------------------------
_LETTER = re.compile(r"\b([A-E])\b")
def _letter_reward(gold: str) -> Callable[[str, str], float]:
    gm = _LETTER.search(gold.strip()[:5]) or _LETTER.search(gold)
    g = gm.group(1).upper() if gm else gold.strip()[:1].upper()
    def r(prompt: str, completion: str) -> float:
        m = _LETTER.search(completion.strip()[:80])
        return float(m is not None and m.group(1).upper() == g)
    return r

_NUM = re.compile(r"-?\d+\.?\d*")
def _number_reward(gold: str) -> Callable[[str, str], float]:
    gm = _NUM.findall(gold.replace(",", "")); g = gm[-1] if gm else gold.strip()
    def r(prompt: str, completion: str) -> float:
        ms = _NUM.findall(completion.replace(",", ""))
        if not ms:
            return 0.0
        try:
            return float(abs(float(ms[-1]) - float(g)) < 1e-4)
        except ValueError:
            return float(ms[-1] == g)
    return r

def _rouge_reward(gold: str) -> Callable[[str, str], float]:
    def r(prompt: str, completion: str) -> float:
        try:
            from rouge import Rouge
            if not completion.strip() or not gold.strip():
                return 0.0
            return float(Rouge().get_scores(completion, gold)[0]["rouge-l"]["f"])
        except Exception:
            return 0.0
    return r

def _editsim_reward(gold: str) -> Callable[[str, str], float]:
    def r(prompt: str, completion: str) -> float:
        try:
            import Levenshtein
            if not gold:
                return 0.0
            d = Levenshtein.distance(completion, gold)
            return float(max(0.0, 1.0 - d / max(len(gold), len(completion), 1)))
        except Exception:
            return 0.0
    return r

_REWARD = {"letter": _letter_reward, "number": _number_reward,
           "rouge": _rouge_reward, "editsim": _editsim_reward}


def _make_loader(dirname: str, metric: str):
    def _load(n: int, seed: int) -> NewTask:
        train = _load_json(dirname, "train")
        test = _load_json(dirname, "test") or _load_json(dirname, "eval")
        rng = random.Random(seed)
        if len(train) > n:
            train = rng.sample(train, n)
        sft = [(e["prompt"], " " + str(e["answer"])) for e in train]
        prompts = [e["prompt"] for e in train]
        evals = [(e["prompt"], str(e["answer"])) for e in test]
        gold_by_prompt = {p: g for p, g in evals}
        rf = _REWARD[metric]

        def reward(prompt: str, completion: str) -> float:
            g = gold_by_prompt.get(prompt)
            if g is None:  # rollout prompts during training: look up via train gold
                g = next((str(e["answer"]) for e in train if e["prompt"] == prompt), None)
            return rf(g)(prompt, completion) if g is not None else 0.0

        return NewTask(name=dirname, sft_examples=sft, rl_prompts=prompts,
                       reward=reward, eval_examples=evals, metric=metric)
    return _load


for _key, (_dir, _metric) in _TASKS.items():
    TASKS.register(_key, _make_loader(_dir, _metric))
