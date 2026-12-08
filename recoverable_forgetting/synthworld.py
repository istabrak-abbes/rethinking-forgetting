"""Synthetic entity-relation worlds for the counterfactual-memory pilot.

A *world* is a set of novel pseudo-word entities plus two functional relations
(also novel pseudo-words).  Capability A = atomic facts of one world, trained
with one template family; evaluation is on

  * hidden-IID:   the same facts asked through UNSEEN paraphrase templates
  * hidden-comp:  2-hop compositions R2(R1(x)) never stated anywhere

Contamination-resistant by construction (all names are generated), verifier is
exact entity match, and the answer space (the entity set) has a known,
controllable cardinality — which lets the Pass@N false-positive check work.
"""

from __future__ import annotations

import random
import re
from typing import Dict, List, Tuple

from .data.tasks import NewTask

_ONSETS = ["br", "cl", "dr", "fl", "gr", "kr", "pl", "sn", "tr", "vl", "zw",
           "th", "qu", "sk", "bl"]
_VOWELS = ["a", "e", "i", "o", "u", "au", "ei", "ou"]
_CODAS = ["x", "n", "rk", "sh", "ld", "mp", "th", "z", "v", "st"]


def _pseudo_word(rng: random.Random) -> str:
    n = rng.choice([2, 3])
    w = ""
    for _ in range(n):
        w += rng.choice(_ONSETS) + rng.choice(_VOWELS)
    return (w + rng.choice(_CODAS)).capitalize()


def make_world(seed: int, n_entities: int = 48) -> Dict:
    """Entities + two functional relations (random mappings, no fixed points)."""
    rng = random.Random(seed)
    ents: List[str] = []
    while len(ents) < n_entities:
        w = _pseudo_word(rng)
        if w not in ents:
            ents.append(w)
    world_name = _pseudo_word(rng)
    rel_names = (_pseudo_word(rng).lower() + "s", _pseudo_word(rng).lower() + "s")

    def _mapping() -> Dict[str, str]:
        tgt = ents[:]
        while True:
            rng.shuffle(tgt)
            if all(a != b for a, b in zip(ents, tgt)):
                return dict(zip(ents, tgt))

    return {"seed": seed, "name": world_name, "entities": ents,
            "rel_names": rel_names, "rels": (_mapping(), _mapping())}


# Template families. TRAIN templates are used for acquisition and restudy;
# HIDDEN templates only ever appear in evaluation.
_TRAIN_T = ["In the world of {w}, who does {x} {r}? Answer: ",
            "{w} fact. {x} {r} exactly one being. It is: "]
_HIDDEN_T = ["Recall {w}: the one that {x} {r} is named: ",
             "Q ({w} lore): {x} {r} whom? A: "]
_COMP_T = ["In {w}, consider whoever {x} {r1}. Who does that being {r2}? Answer: "]


def _fact_items(world, templates) -> List[Tuple[str, str]]:
    out = []
    for ri, rel in enumerate(world["rels"]):
        r = world["rel_names"][ri]
        for x, y in rel.items():
            for t in templates:
                out.append((t.format(w=world["name"], x=x, r=r), y))
    return out


def comp_items(world) -> List[Tuple[str, str]]:
    r1n, r2n = world["rel_names"]
    r1, r2 = world["rels"]
    return [(_COMP_T[0].format(w=world["name"], x=x, r1=r1n, r2=r2n), r2[r1[x]])
            for x in world["entities"]]


def make_verifier(gold: str):
    g = gold.strip().lower()
    return lambda c: float(bool(re.search(r"\b" + re.escape(g) + r"\b",
                                          (c or "").strip().lower()[:80])))


def world_reward(world):
    """reward(prompt, completion) usable by the SFT/eval plumbing: looks up the
    gold for the prompt from a closed table."""
    table = {}
    for p, y in _fact_items(world, _TRAIN_T) + _fact_items(world, _HIDDEN_T) \
            + comp_items(world):
        table[p] = y
    def reward(prompt: str, completion: str) -> float:
        y = table.get(prompt)
        return make_verifier(y)(completion) if y else 0.0
    return reward


def world_task(world, permute_labels: bool = False, seed: int = 0) -> NewTask:
    """Acquisition task: ALL atomic facts under the TRAIN templates.
    ``permute_labels`` produces the exposure control (same inputs, deranged
    golds), which by design contains no information about the true mappings."""
    items = _fact_items(world, _TRAIN_T)
    if permute_labels:
        rng = random.Random(seed + 4242)
        golds = [y for _, y in items]
        while True:
            rng.shuffle(golds)
            if all(g != y for g, (_, y) in zip(golds, items)):
                break
        items = [(p, g) for (p, _), g in zip(items, golds)]
    rng = random.Random(seed)
    rng.shuffle(items)
    return NewTask(
        name=f"synthworld_{world['name'].lower()}" + ("_perm" if permute_labels else ""),
        sft_examples=[(p, " " + y) for p, y in items],
        rl_prompts=[p for p, _ in items],
        reward=world_reward(world),
        eval_examples=items,
        metric="match",
    )


def hidden_iid_items(world) -> List[Tuple[str, str]]:
    return _fact_items(world, _HIDDEN_T)
