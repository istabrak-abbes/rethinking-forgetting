"""Fictional-entity factual-recall corpora for the counterfactual-memory study.

This is the natural-language analogue of ``recode``'s arbitrary A..N codebook.
Instead of binding DBpedia semantics to an arbitrary output code, every branch
learns genuine closed-book *facts* about fictional people: each entity has a
small fixed set of attributes (profession / home city / instrument / pet), each
drawn from a fixed value vocabulary, and the "memory" under test is ordinary
factual recall queried in natural language::

    Q: What is Marlowe Ashcroft's instrument? A: violin

Three globally DISJOINT entity splits are generated from one seeded pool so the
counterfactual pipeline has an *acquired* set (A), a matched *novice* set (B)
the branch never studies, and a shared *interference* set (C) every branch is
trained on in phase B.  Because facts are never seen at pretraining, phase-A
recall isolates the taught binding just as the arbitrary codebook did, but the
answer convention is now natural language rather than an artificial code.

Registered tasks:
  * ``synthfacts_acquired``      -- facts about entity split A
  * ``synthfacts_novice``        -- facts about entity split B (matched control)
  * ``synthfacts_interference``  -- facts about entity split C (phase-B task)

All three share the same seed-derived global entity pool, so their entities are
disjoint by construction (a partition of the pool).
"""

from __future__ import annotations

import random
import re
from typing import Callable, Dict, List, Sequence, Tuple, Union

from .tasks import TASKS, NewTask

# Fixed number of fictional entities per split. Kept as a module constant (not
# derived from the requested ``n``) so every task load partitions the *same*
# global pool and the three splits stay globally disjoint and stable across
# calls, regardless of which task is requested first.
DEFAULT_ENTITIES_PER_SPLIT = 60
SPLITS = ("acquired", "novice", "interference")

# Name pools: 40 x 40 = 1600 combinations, ample for 3 x 100 disjoint entities.
_FIRST_NAMES = [
    "Marlowe", "Cassian", "Delphine", "Rowan", "Sabine", "Thaddeus", "Isolde",
    "Ambrose", "Odette", "Leander", "Beatrix", "Cormac", "Lucinda", "Everett",
    "Ottoline", "Barnaby", "Seraphina", "Percival", "Cordelia", "Ignatius",
    "Wilhelmina", "Ferdinand", "Anouk", "Balthazar", "Clementine", "Reginald",
    "Genevieve", "Alaric", "Philippa", "Montgomery", "Rosalind", "Fitzgerald",
    "Evangeline", "Peregrine", "Arabella", "Bartholomew", "Henrietta",
    "Constantine", "Marguerite", "Octavian",
]
_LAST_NAMES = [
    "Ashcroft", "Blackwood", "Fairweather", "Hollis", "Montague", "Prescott",
    "Whitlock", "Ravenscroft", "Thornbury", "Underhill", "Calloway", "Devereux",
    "Fenwick", "Harrington", "Kingsley", "Lockwood", "Marchetti", "Norwood",
    "Pemberton", "Quill", "Rutherford", "Sinclair", "Thistlewood", "Vance",
    "Wexford", "Abernathy", "Bramblewood", "Crowther", "Dunmore", "Ellsworth",
    "Fairfax", "Grimsby", "Havelock", "Ironwood", "Larkspur", "Merriweather",
    "Nightingale", "Oakhurst", "Pennington", "Rosewater",
]

# Attribute value vocabularies: single-word, single-to-few token values.
ATTRIBUTE_VALUES: Dict[str, List[str]] = {
    "profession": [
        "baker", "painter", "sailor", "teacher", "plumber", "chef", "dancer",
        "pilot", "farmer", "jeweler", "novelist", "botanist", "sculptor",
        "blacksmith", "cartographer", "astronomer",
    ],
    "home_city": [
        "Portland", "Denver", "Austin", "Seattle", "Boston", "Tucson",
        "Nashville", "Orlando", "Buffalo", "Fresno", "Wichita", "Raleigh",
        "Spokane", "Albany", "Boise", "Tacoma",
    ],
    "instrument": [
        "violin", "piano", "flute", "cello", "trumpet", "harp", "banjo",
        "oboe", "clarinet", "guitar", "accordion", "saxophone", "viola",
        "mandolin", "bassoon", "ukulele",
    ],
    "pet": [
        "cat", "dog", "parrot", "rabbit", "hamster", "turtle", "ferret",
        "canary", "gecko", "goldfish", "tarantula", "hedgehog", "iguana",
        "chinchilla", "cockatoo", "terrier",
    ],
}
# Fixed attribute order; the human-readable label used in the query prompt.
ATTRIBUTES: Tuple[str, ...] = tuple(ATTRIBUTE_VALUES)
ATTRIBUTE_LABELS: Dict[str, str] = {a: a.replace("_", " ") for a in ATTRIBUTES}

# Four semantically equivalent but lexically distinct views of every fact. The
# two acquisition variants and restoration are training-only; evaluation is
# never placed in an SFT example. Keeping the templates deterministic makes the
# linguistic holdout auditable (unlike model-generated paraphrases, which may
# silently copy the source question or alter its meaning).
SEMANTIC_FACT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "acquisition": {
        "profession": "Q: What is {name}'s profession? A:",
        "home_city": "Q: In which city does {name} live? A:",
        "instrument": "Q: Which instrument does {name} play? A:",
        "pet": "Q: What kind of pet does {name} have? A:",
    },
    "acquisition_alt": {
        "profession": "Study this fact: {name}'s occupation is",
        "home_city": "Study this fact: {name} resides in",
        "instrument": "Study this fact: {name}'s musical instrument is",
        "pet": "Study this fact: {name}'s pet is a",
    },
    "restoration": {
        "profession": "Complete the fact: {name} works as a",
        "home_city": "Complete the fact: {name}'s home city is",
        "instrument": "Complete the fact: {name} is known to play the",
        "pet": "Complete the fact: {name} keeps a pet",
    },
    "evaluation": {
        "profession": "Question: What does {name} do for a living?\nAnswer:",
        "home_city": "Question: Where does {name} make their home?\nAnswer:",
        "instrument": "Question: What musical instrument is associated with {name}?\nAnswer:",
        "pet": "Question: Which animal is {name}'s companion?\nAnswer:",
    },
}

# An Entity is (full_name, {attribute: value}).
Entity = Tuple[str, Dict[str, str]]


def value_verifier(correct: str, candidates: Sequence[str]):
    """Boundary-aware verifier for a single-word factual answer.

    Mirrors ``codebook_memory.code_verifier`` but for natural-language words:
    the earliest standalone value from the attribute's vocabulary wins,
    case-insensitively, so a stray substring inside a longer word cannot match.
    """

    pats = {
        c: re.compile(r"\b" + re.escape(c) + r"\b", re.IGNORECASE)
        for c in candidates
    }
    correct_l = correct.lower()

    def _verify(completion: str) -> bool:
        text = (completion or "").strip()
        hits = []
        for cand, pat in pats.items():
            match = pat.search(text)
            if match:
                hits.append((match.start(), cand))
        return bool(hits) and min(hits)[1].lower() == correct_l

    return _verify


def _fact_prompt(name: str, attribute: str) -> str:
    return f"Q: What is {name}'s {ATTRIBUTE_LABELS[attribute]}? A:"


def _unique_names(rng: random.Random, count: int) -> List[str]:
    """Deterministically draw ``count`` distinct full names from the pools."""
    combos = [f"{first} {last}" for first in _FIRST_NAMES for last in _LAST_NAMES]
    rng.shuffle(combos)
    if count > len(combos):
        raise ValueError(f"name pool exhausted: need {count}, have {len(combos)}")
    return combos[:count]


def build_entity_splits(
    seed: int, n_per_split: int = DEFAULT_ENTITIES_PER_SPLIT,
) -> Dict[str, List[Entity]]:
    """Deterministically build the three DISJOINT entity splits from one pool.

    Names and attribute values are drawn from a single seeded RNG, then the pool
    is partitioned into acquired / novice / interference, guaranteeing the three
    splits share no entity.
    """
    rng = random.Random(seed + 4242)
    names = _unique_names(rng, len(SPLITS) * n_per_split)
    entities: List[Entity] = []
    for name in names:
        attrs = {attr: rng.choice(vals) for attr, vals in ATTRIBUTE_VALUES.items()}
        entities.append((name, attrs))
    return {
        split: entities[i * n_per_split:(i + 1) * n_per_split]
        for i, split in enumerate(SPLITS)
    }


def build_fact_task(name: str, entities: Sequence[Entity]) -> NewTask:
    """Build a ``NewTask`` of one QA item per (entity, attribute) fact.

    Closed-book factual recall is tested on the *taught* facts, so the eval set
    reuses the same (entity, attribute) queries as the train set (standard for
    closed-book recall).
    """
    sft: List[Tuple[str, str]] = []
    evals: List[Tuple[str, str]] = []
    attr_of: Dict[str, str] = {}
    for ename, attrs in entities:
        for attr in ATTRIBUTES:
            value = attrs[attr]
            prompt = _fact_prompt(ename, attr)
            sft.append((prompt, " " + value))
            evals.append((prompt, value))
            attr_of[prompt] = attr
    gold = {p: g for p, g in evals}

    def reward(prompt: str, completion: str) -> float:
        answer = gold.get(prompt)
        if answer is None:
            return 0.0
        attr = attr_of[prompt]
        return float(value_verifier(answer, ATTRIBUTE_VALUES[attr])(completion))

    return NewTask(
        name=name,
        sft_examples=sft,
        rl_prompts=[p for p, _ in sft],
        reward=reward,
        eval_examples=evals,
        metric="match",
    )


def semantic_fact_prompt(name: str, attribute: str, view: str) -> str:
    """Render one factual query under a named, disjoint linguistic view."""
    if view not in SEMANTIC_FACT_TEMPLATES:
        raise ValueError(f"unknown semantic fact view: {view}")
    return SEMANTIC_FACT_TEMPLATES[view][attribute].format(name=name)


def build_semantic_fact_task(
    name: str,
    entities: Sequence[Entity],
    train_view: Union[str, Sequence[str]],
    eval_view: str = "evaluation",
) -> NewTask:
    """Train on one or more linguistic views and score a separate held-out view.

    The underlying entity--attribute--value bindings are identical across the
    two views, but no evaluation prompt is included in ``sft_examples``.  This
    lets an experiment distinguish semantic recall from exact prompt replay.
    """
    sft: List[Tuple[str, str]] = []
    evals: List[Tuple[str, str]] = []
    eval_attr: Dict[str, str] = {}
    eval_gold: Dict[str, str] = {}
    train_views = [train_view] if isinstance(train_view, str) else list(train_view)
    if not train_views:
        raise ValueError("at least one semantic fact training view is required")
    for entity_name, attrs in entities:
        for attr in ATTRIBUTES:
            value = attrs[attr]
            eval_prompt = semantic_fact_prompt(entity_name, attr, eval_view)
            for view in train_views:
                train_prompt = semantic_fact_prompt(entity_name, attr, view)
                sft.append((train_prompt, " " + value))
            evals.append((eval_prompt, value))
            eval_attr[eval_prompt] = attr
            eval_gold[eval_prompt] = value

    def reward(prompt: str, completion: str) -> float:
        answer = eval_gold.get(prompt)
        if answer is None:
            return 0.0
        attr = eval_attr[prompt]
        return float(value_verifier(answer, ATTRIBUTE_VALUES[attr])(completion))

    return NewTask(
        name=name,
        sft_examples=sft,
        rl_prompts=[p for p, _ in sft],
        reward=reward,
        eval_examples=evals,
        metric="match",
    )


def load_synthfacts_bundle(
    seed: int, n_per_split: int = DEFAULT_ENTITIES_PER_SPLIT,
) -> Dict[str, NewTask]:
    """Return the acquired / novice / interference tasks for a given seed."""
    splits = build_entity_splits(seed, n_per_split)
    return {name: build_fact_task(f"synthfacts_{name}", ents)
            for name, ents in splits.items()}


def _make_loader(split: str) -> Callable[[int, int], NewTask]:
    def _load(n: int, seed: int) -> NewTask:
        # ``n`` is accepted for loader-API compatibility but the entity count is
        # fixed by the module constant so the three splits stay globally disjoint
        # (see DEFAULT_ENTITIES_PER_SPLIT).
        splits = build_entity_splits(seed)
        return build_fact_task(f"synthfacts_{split}", splits[split])
    return _load


for _split in SPLITS:
    TASKS.register(f"synthfacts_{_split}", _make_loader(_split))
