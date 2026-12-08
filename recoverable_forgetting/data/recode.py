"""Answer-interface recoding and alias-multiplicity variants of DBpedia.

Two causal manipulations that hold the SEMANTIC task fixed and vary only the
output interface:

* ``dbpedia_if_{natural|letter|code1|uuid}`` — the same 14-way classification
  trained through different answer codes (natural names / letters A..N /
  short pseudo-word codes / multi-token UUID-like codes).  If apparent
  forgetting after interference changes several-fold across interfaces while
  cued semantic accuracy stays stable, interface binding, not knowledge loss,
  is what breaks.

* ``dbpedia_alias{1|2|4|8}`` — each class has m equally valid pseudo-word
  aliases (all novel words: length- and corpus-frequency-matched by
  construction); each training example supervises ONE alias, the verifier
  accepts ANY alias of the correct class.  This varies cross-example gradient
  coherence at fixed semantics — the clean version of "target sharpness".
"""

from __future__ import annotations

import random
import string
from typing import List

from .classification import _label_verifier, _rows
from .tasks import TASKS, NewTask

_N_CLS = 14
_LETTERS = list(string.ascii_uppercase[:_N_CLS])


def _pseudo_codes(rng: random.Random, n: int, syllables: int = 2) -> List[str]:
    ons = ["br", "cl", "dr", "fl", "gr", "kr", "pl", "sn", "tr", "vl"]
    vow = ["a", "e", "i", "o", "u"]
    out = []
    while len(out) < n:
        w = "".join(rng.choice(ons) + rng.choice(vow) for _ in range(syllables))
        if w not in out:
            out.append(w)
    return out


def _uuid_codes(rng: random.Random, n: int) -> List[str]:
    out = set()
    while len(out) < n:
        out.add(f"{rng.choice(string.ascii_uppercase)}{rng.choice(string.ascii_uppercase)}"
                f"-{rng.randint(1000, 9999)}")
    return sorted(out)


def _codes_for(kind: str, seed: int, natural: List[str]) -> List[str]:
    rng = random.Random(9000 + seed)
    if kind == "natural":
        return natural
    if kind == "letter":
        return _LETTERS[: len(natural)]
    if kind == "code1":
        return _pseudo_codes(rng, len(natural))
    if kind == "uuid":
        return _uuid_codes(rng, len(natural))
    raise ValueError(kind)


def _iface_prompt(text: str, codes: List[str]) -> str:
    opts = ", ".join(codes)
    return (f"Classify the following text into one of these categories: {opts}.\n"
            f"Text: {text.strip()[:1200]}\nCategory:")


def _make_iface_loader(kind: str):
    def _load(n: int, seed: int) -> NewTask:
        rows, names = _rows("dbpedia", n, seed)
        if rows is None:
            raise SystemExit("dbpedia unavailable offline")
        codes = _codes_for(kind, 42, names)      # mapping fixed across seeds
        sft, prompts, evals = [], [], []
        for text, lab in rows:
            p = _iface_prompt(text, codes)
            sft.append((p, " " + codes[lab]))
            prompts.append(p)
            evals.append((p, codes[lab]))
        gold = {p: g for p, g in evals}

        def reward(prompt: str, completion: str) -> float:
            g = gold.get(prompt)
            return float(_label_verifier(g, codes)(completion)) if g else 0.0

        return NewTask(name=f"dbpedia_if_{kind}", sft_examples=sft,
                       rl_prompts=prompts, reward=reward, eval_examples=evals)
    return _load


_ALIAS_PROMPT = ("Read the text and output its category code.\n"
                 "Text: {text}\nCategory code:")


def _make_alias_loader(m: int):
    def _load(n: int, seed: int) -> NewTask:
        rows, names = _rows("dbpedia", n, seed)
        if rows is None:
            raise SystemExit("dbpedia unavailable offline")
        rng = random.Random(7000)                # alias table fixed across seeds
        flat = _pseudo_codes(rng, _N_CLS * m)
        aliases = [flat[i * m:(i + 1) * m] for i in range(_N_CLS)]
        all_codes = [a for al in aliases for a in al]
        sft, prompts, evals = [], [], []
        pick = random.Random(seed + 31)
        for text, lab in rows:
            p = _ALIAS_PROMPT.format(text=text.strip()[:1200])
            sft.append((p, " " + pick.choice(aliases[lab])))
            prompts.append(p)
            evals.append((p, aliases[lab][0]))   # gold = canonical alias
        cls_of = {a: i for i, al in enumerate(aliases) for a in al}
        gold_cls = {p: cls_of[g] for p, g in evals}

        def reward(prompt: str, completion: str) -> float:
            gc = gold_cls.get(prompt)
            if gc is None:
                return 0.0
            g = (completion or "").strip().lower()
            hits = [(g.find(a.lower()), a) for a in all_codes if a.lower() in g]
            hits = [(pos, a) for pos, a in hits if pos >= 0]
            return float(bool(hits) and cls_of[min(hits)[1]] == gc)

        return NewTask(name=f"dbpedia_alias{m}", sft_examples=sft,
                       rl_prompts=prompts, reward=reward, eval_examples=evals)
    return _load


for _kind in ("natural", "letter", "code1", "uuid"):
    TASKS.register(f"dbpedia_if_{_kind}", _make_iface_loader(_kind))
for _m in (1, 2, 4, 8):
    TASKS.register(f"dbpedia_alias{_m}", _make_alias_loader(_m))
