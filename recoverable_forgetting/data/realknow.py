"""Real short-answer factual-QA corpus for the *real pretrained-knowledge*
counterfactual-memory study.

This is the real-knowledge analogue of ``synthfacts`` (fictional facts the model
must first learn in phase A). Here the questions are drawn from a genuine
short-answer factual-QA dataset (SQuAD v2, restricted to its answerable items)
and posed *closed-book* -- the passage is dropped, so only the question is
shown::

    Q: In what country is Normandy located? A: France

Because the facts are real, whether the base model can already answer a given
item is an empirical property of its pretraining, not something a phase-A study
teaches. That is exactly the split the study needs (computed at run time against
the built base model, see ``realknow_memory``):

  * acquired set -- items the base answers CORRECTLY at baseline (already known,
                    no phase-A training),
  * novice set   -- items the base answers INCORRECTLY at baseline (base-unknown),
                    subsampled to MATCH the acquired set on a difficulty proxy
                    (answer token-length distribution) and equal size.

SQuAD v2 is used because it is the only real short-answer factual-QA set already
cached in this repo's HF cache (checked against
``.cache/huggingface/datasets``); TriviaQA / NaturalQuestions / WebQuestions are
not cached. Only answerable items are kept, and each is posed closed-book, so the
base-known/base-unknown split is a clean read on pretraining coverage.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from typing import Callable, Dict, List, Sequence, Tuple

from .tasks import NewTask

# HF dataset the closed-book pool is drawn from (cached; see module docstring).
SQUAD_PATH = "rajpurkar/squad_v2"
SQUAD_SPLIT = "validation"

# A QA item: {"id", "question", "answers": [str, ...]} where answers holds the
# distinct acceptable gold spans for that question.
QAItem = Dict[str, object]

_ARTICLES = re.compile(r"\b(?:a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s]")


def _normalize(text: str) -> str:
    """SQuAD-style answer normalisation: casefold, drop punctuation/articles."""
    text = (text or "").lower()
    text = _PUNCT.sub(" ", text)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def _answer_segment(completion: str) -> str:
    """The model's actual answer: the first line, before any new Q/continuation.

    Closed-book models often ramble after the answer; scoring the whole
    continuation would credit a stray later mention. The answer is the text up to
    the first newline or a fresh ``Q:``/``Question:`` prompt echo.
    """
    text = (completion or "").strip()
    for sep in ("\n", "Q:", "Question:", "A:"):
        idx = text.find(sep)
        if idx > 0:
            text = text[:idx]
    return text.strip()


def answer_verifier(golds: Sequence[str]):
    """Boundary-aware verifier for a real short-answer QA item.

    Mirrors ``synthfacts.value_verifier`` (word-boundary, case-insensitive) but
    without a closed candidate vocabulary: the model's answer segment is
    normalised and a gold is a hit only if it appears as a standalone token-run
    (so a substring inside a longer word cannot match). Any accepted gold variant
    counts.
    """
    norm_golds = [g for g in (_normalize(x) for x in golds) if g]

    def _verify(completion: str) -> bool:
        seg = _normalize(_answer_segment(completion))
        if not seg or not norm_golds:
            return False
        for g in norm_golds:
            # normalised text is single-space-joined tokens, so a leading/
            # trailing space (or string edge) is the token boundary.
            if re.search(r"(?:^| )" + re.escape(g) + r"(?: |$)", seg):
                return True
        return False

    return _verify


def qa_prompt(question: str) -> str:
    return f"Q: {question.strip()} A:"


def alternate_qa_prompt(question: str) -> str:
    """Semantically equivalent QA instruction with a distinct surface format."""
    return ("Answer the following factual question with a short phrase.\n"
            f"Question: {question.strip()}\nAnswer:")


def bare_qa_prompt(question: str) -> str:
    """Minimal question/answer separator with no ``Q:`` marker."""
    return f"{question.strip()}\nAnswer:"


def xml_qa_prompt(question: str) -> str:
    """Tag-delimited interface; semantics and requested answer stay fixed."""
    return f"<question>{question.strip()}</question>\n<answer>"


def json_qa_prompt(question: str) -> str:
    """JSON-like interface ending exactly where the short answer begins."""
    escaped = question.strip().replace("\\", "\\\\").replace('"', '\\"')
    return f'{{"question": "{escaped}", "short_answer": "'


def suffix_instruction_qa_prompt(question: str) -> str:
    """Move the response instruction after the unchanged question."""
    return (f"{question.strip()}\n"
            "Respond with only the short factual answer:")


SYNTAX_PROMPT_FNS: Dict[str, Callable[[str], str]] = {
    "canonical": qa_prompt,
    "instruction": alternate_qa_prompt,
    "bare": bare_qa_prompt,
    "suffix_instruction": suffix_instruction_qa_prompt,
    "xml": xml_qa_prompt,
    "json": json_qa_prompt,
}


def _try_squad():
    try:
        from datasets import load_dataset

        return load_dataset(SQUAD_PATH, split=SQUAD_SPLIT)
    except Exception:
        return None


def load_realknow_pool(seed: int, n: int) -> List[QAItem]:
    """Deterministically build a pool of ``n`` closed-book short-answer QA items.

    Answerable SQuAD v2 items only, de-duplicated by normalised question so the
    pool has distinct facts, then seed-shuffled and truncated to ``n``.
    """
    ds = _try_squad()
    if ds is None:
        raise SystemExit(
            f"realknow: {SQUAD_PATH} not available from the HF cache. It is the "
            "only cached real short-answer QA set; TriviaQA / NaturalQuestions / "
            "WebQuestions would need downloading (HF_HUB_OFFLINE=0)."
        )
    rng = random.Random(seed + 7777)
    order = list(range(len(ds)))
    rng.shuffle(order)
    pool: List[QAItem] = []
    seen: set = set()
    for i in order:
        row = ds[i]
        golds = [a for a in row["answers"]["text"] if a and a.strip()]
        if not golds:  # unanswerable SQuAD v2 item -> skip
            continue
        key = _normalize(row["question"])
        if not key or key in seen:
            continue
        seen.add(key)
        # distinct gold variants, order preserved
        variants: List[str] = []
        for g in golds:
            if g not in variants:
                variants.append(g)
        pool.append({"id": row["id"], "question": row["question"],
                     "answers": variants})
        if len(pool) >= n:
            break
    return pool


def build_prompted_qa_task(
    name: str,
    items: Sequence[QAItem],
    prompt_fn: Callable[[str], str],
) -> NewTask:
    """Build a QA task under a caller-specified, semantics-preserving format."""
    sft: List[Tuple[str, str]] = []
    evals: List[Tuple[str, str]] = []
    golds_of: Dict[str, List[str]] = {}
    for it in items:
        prompt = prompt_fn(str(it["question"]))
        variants = list(it["answers"])  # type: ignore[arg-type]
        sft.append((prompt, " " + variants[0]))
        evals.append((prompt, variants[0]))
        golds_of[prompt] = variants

    def reward(prompt: str, completion: str) -> float:
        variants = golds_of.get(prompt)
        if not variants:
            return 0.0
        return float(answer_verifier(variants)(completion))

    return NewTask(
        name=name,
        sft_examples=sft,
        rl_prompts=[p for p, _ in sft],
        reward=reward,
        eval_examples=evals,
        metric="match",
    )


def build_qa_task(name: str, items: Sequence[QAItem]) -> NewTask:
    """Build a closed-book QA ``NewTask`` from a list of items.

    As with closed-book fact recall the eval set reuses the train prompts; the
    SFT target is the primary gold span, while the verifier reward accepts any
    gold variant for that question.
    """
    return build_prompted_qa_task(name, items, qa_prompt)


def build_disjoint_restudy_task(
    name: str,
    train_items: Sequence[QAItem],
    eval_items: Sequence[QAItem],
    train_prompt_fn: Callable[[str], str] = qa_prompt,
) -> NewTask:
    """Restudy one item set and evaluate another disjoint item set.

    Cross-item recovery identifies a shared restorative component, but by itself
    does not distinguish an output interface from task-state/basin reinstatement.
    ``train_prompt_fn`` permits a surface-format transfer control while keeping
    evaluation in the canonical format.
    """
    sft: List[Tuple[str, str]] = []
    for it in train_items:
        sft.append((train_prompt_fn(str(it["question"])),
                    " " + str(it["answers"][0])))
    evals: List[Tuple[str, str]] = []
    golds_of: Dict[str, List[str]] = {}
    for it in eval_items:
        p = qa_prompt(str(it["question"])); variants = list(it["answers"])
        evals.append((p, variants[0])); golds_of[p] = variants

    def reward(prompt: str, completion: str) -> float:
        variants = golds_of.get(prompt)
        return float(bool(variants) and answer_verifier(variants)(completion))

    return NewTask(name=name, sft_examples=sft, rl_prompts=[p for p, _ in sft],
                   reward=reward, eval_examples=evals, metric="match")


def build_paraphrase_restudy_task(
    name: str, items: Sequence[QAItem], paraphrases: Sequence[str],
) -> NewTask:
    """Restudy task whose SFT prompts are PARAPHRASED questions but whose eval
    prompts are the ORIGINAL questions (same gold answers).

    Tests whether re-acquiring the fact through a \emph{different surface form}
    restores recall on the original surface---i.e.\ whether the persistent trace
    is semantic (transfers across phrasing) or surface-form memorization.
    """
    sft: List[Tuple[str, str]] = []
    evals: List[Tuple[str, str]] = []
    golds_of: Dict[str, List[str]] = {}
    for it, para in zip(items, paraphrases):
        variants = list(it["answers"])  # type: ignore[arg-type]
        sft.append((qa_prompt(str(para)), " " + variants[0]))        # train on paraphrase
        orig = qa_prompt(str(it["question"]))
        evals.append((orig, variants[0]))                            # eval on original
        golds_of[orig] = variants

    def reward(prompt: str, completion: str) -> float:
        variants = golds_of.get(prompt)
        return float(bool(variants) and answer_verifier(variants)(completion))

    return NewTask(name=name, sft_examples=sft, rl_prompts=[p for p, _ in sft],
                   reward=reward, eval_examples=evals, metric="match")


def answer_tok_len(tokenizer, answer: str) -> int:
    """Token length of a (leading-space) answer span, the difficulty proxy."""
    return len(tokenizer(" " + answer, add_special_tokens=False).input_ids)


def match_novice_to_acquired(
    acquired: Sequence[QAItem], novice_pool: Sequence[QAItem],
    tokenizer, seed: int, n_bins: int = 6,
) -> List[QAItem]:
    """Subsample ``novice_pool`` to match ``acquired`` on answer token-length.

    The acquired set's answer-token-length histogram (bucketed, longest bucket
    capped at ``n_bins``) is reproduced bucket-for-bucket from the base-unknown
    pool so the two sets are equal size and difficulty-matched on how much answer
    text must be produced; any bucket deficit is back-filled from the remaining
    base-unknown items so the sizes always match exactly.
    """
    rng = random.Random(seed + 9999)

    def bucket(item: QAItem) -> int:
        return min(answer_tok_len(tokenizer, str(item["answers"][0])), n_bins)

    acq_hist = Counter(bucket(it) for it in acquired)
    by_bucket: Dict[int, List[QAItem]] = defaultdict(list)
    for it in novice_pool:
        by_bucket[bucket(it)].append(it)
    for lst in by_bucket.values():
        rng.shuffle(lst)

    chosen: List[QAItem] = []
    deficit = 0
    for b, need in acq_hist.items():
        avail = by_bucket[b]
        take = min(need, len(avail))
        chosen.extend(avail[:take])
        by_bucket[b] = avail[take:]
        deficit += need - take
    if deficit:
        remaining = [it for lst in by_bucket.values() for it in lst]
        rng.shuffle(remaining)
        chosen.extend(remaining[:deficit])
    return chosen[:len(acquired)]


def match_novice_by_scramble(
    acquired: Sequence[QAItem], seed: int,
) -> List[QAItem]:
    """Build a *binding-scrambled* novice from the acquired (base-known) set.

    The strongest difficulty control for the restoration-savings test: keep the
    acquired questions and the acquired answer *strings* exactly, but re-pair them
    under a derangement so every question is bound to a *different* item's answer.

      acquired:  q_i -> a_i          (the true, pretrained binding)
      novice:    q_i -> a_{perm(i)}  (a false binding the base never learned)

    The two sets are then identical on answer-string producibility (literally the
    same multiset of answers) *and* on question difficulty (the same questions),
    so they differ only in whether the specific q->a association was present in
    pretraining -- isolating the ``base-unknown items just have intrinsically
    harder x->y bindings'' confound that answer-length / answer-log-prob matching
    leaves open. ``perm`` is a derangement (no fixed points) and is further
    constrained so the assigned answer's normalised form differs from the
    question's true answer, so every novice item is a genuinely wrong (hence
    base-incorrect, never-pretrained) binding.
    """
    rng = random.Random(seed + 5150)
    items = list(acquired)
    n = len(items)
    ans = [str(it["answers"][0]) for it in items]
    norm = [_normalize(a) for a in ans]

    idx = list(range(n))
    for _ in range(200):
        rng.shuffle(idx)
        # a valid scramble: no fixed point and a genuinely different answer string
        if all(idx[i] != i and norm[idx[i]] != norm[i] for i in range(n)):
            break
    else:
        # fall back to a single rotation, then locally repair any same-answer ties
        idx = [(i + 1) % n for i in range(n)]
        for i in range(n):
            if idx[i] == i or norm[idx[i]] == norm[i]:
                for j in range(n):
                    if j != i and idx[j] != i and norm[j] != norm[i] and norm[idx[j]] != norm[idx[i]]:
                        idx[i], idx[j] = idx[j], idx[i]
                        break

    novice: List[QAItem] = []
    for i, it in enumerate(items):
        novice.append({
            "id": f"scram_{it['id']}",
            "question": it["question"],
            "answers": [ans[idx[i]]],
        })
    return novice


def match_novice_by_score(
    acquired: Sequence[QAItem], novice_pool: Sequence[QAItem],
    acq_scores: Sequence[float], nov_scores: Sequence[float],
    seed: int, n_bins: int = 8,
) -> List[QAItem]:
    """Subsample ``novice_pool`` to match ``acquired`` on a scalar score.

    Used to match on a \emph{learnability} proxy (the base model's unconditional
    answer log-probability) rather than only answer length: the acquired set's
    score distribution is binned into ``n_bins`` quantile buckets and reproduced
    bucket-for-bucket from the novice pool, so the two sets are equal size and
    matched on how easy their answer strings are for the base model to produce
    -- controlling for the ``rare answers are just harder to learn'' confound.
    """
    import numpy as np

    rng = random.Random(seed + 4242)
    edges = np.quantile(np.asarray(acq_scores, dtype=float),
                        np.linspace(0.0, 1.0, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf

    def _bin(x: float) -> int:
        return int(np.searchsorted(edges, x, side="right") - 1)

    acq_hist = Counter(_bin(s) for s in acq_scores)
    by_bin: Dict[int, List[QAItem]] = defaultdict(list)
    for it, s in zip(novice_pool, nov_scores):
        by_bin[_bin(s)].append(it)
    for lst in by_bin.values():
        rng.shuffle(lst)

    chosen: List[QAItem] = []
    deficit = 0
    for b, need in acq_hist.items():
        avail = by_bin[b]
        take = min(need, len(avail))
        chosen.extend(avail[:take])
        by_bin[b] = avail[take:]
        deficit += need - take
    if deficit:
        remaining = [it for lst in by_bin.values() for it in lst]
        rng.shuffle(remaining)
        chosen.extend(remaining[:deficit])
    return chosen[:len(acquired)]
