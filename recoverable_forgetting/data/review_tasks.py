"""Review-only generative interference with an explicit official test split."""
import dataclasses
import random
from pathlib import Path
from .tasks import TASKS, _try_hf, _finalise

REVIEW_CACHE = str(Path(__file__).resolve().parents[2] / "data/review_20260907/hf_datasets")


def heldout_interference(cfg, original):
    """Disjoint DBpedia examples; the historical loader evaluates its training rows."""
    if cfg.task == "review_gsm8k":
        return original
    if cfg.task != "dbpedia" or original.name != "dbpedia":
        raise ValueError("Review utility evaluation requires real DBpedia or official GSM8K")
    from .classification import _rows, _prompt, _label_verifier
    from .tasks import NewTask
    rows, names = _rows("dbpedia", 8192, cfg.seed + 1000003)
    if rows is None:
        raise RuntimeError("DBpedia cache missing; synthetic fallback forbidden")
    excluded = {p for p, _ in original.sft_examples}
    evals = []
    for text, label in rows:
        prompt = _prompt(text, names)
        if prompt not in excluded:
            evals.append((prompt, names[label]))
            excluded.add(prompt)
        if len(evals) == 128:
            break
    if len(evals) != 128:
        raise ValueError("Not enough disjoint DBpedia examples")
    golds = dict(evals)
    def reward(prompt, completion):
        return float(_label_verifier(golds[prompt], names)(completion))
    return NewTask("review_dbpedia_disjoint", [], [], reward, evals)


@TASKS.register("review_gsm8k")
def review_gsm8k(n, seed):
    train = _try_hf("openai/gsm8k", "main", split="train", cache_dir=REVIEW_CACHE)
    test = _try_hf("openai/gsm8k", "main", split="test", cache_dir=REVIEW_CACHE)
    if train is None or test is None:
        raise RuntimeError("Official GSM8K train/test cache required; synthetic fallback forbidden")
    rng = random.Random(seed)
    sft, train_evals, test_evals = [], [], []
    for index in rng.sample(range(len(train)), min(n, len(train))):
        row = train[index]
        prompt = f"Q: {row['question']}\nA:"
        sft.append((prompt, " " + row["answer"]))
        train_evals.append((prompt, row["answer"].split("####")[-1].strip()))
    for row in test:
        test_evals.append((f"Q: {row['question']}\nA:", row["answer"].split("####")[-1].strip()))
    train_prompts = {p for p, _ in sft}
    if train_prompts & {p for p, _ in test_evals}:
        raise ValueError("GSM8K train/test question overlap")
    task = _finalise("review_gsm8k", sft, [p for p, _ in sft], train_evals + test_evals)
    return dataclasses.replace(task, eval_examples=test_evals)
