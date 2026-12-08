"""Shared batching utilities for the trainers (prompt-masked LM batches)."""

from __future__ import annotations

import random
from typing import Iterator, List, Tuple


def iter_sft_batches(
    examples: List[Tuple[str, str]],
    tokenizer,
    seq_len: int,
    batch_size: int,
    device,
    seed: int = 42,
):
    """Yield prompt-masked causal-LM batches forever (cycling, shuffled).

    Labels over the prompt span are set to ``-100`` so loss is only taken on
    the completion -- the standard supervised fine-tuning target.
    """
    import torch

    rng = random.Random(seed)
    order = list(range(len(examples)))
    pad_id = tokenizer.pad_token_id

    def encode(prompt: str, completion: str):
        p = tokenizer(prompt, add_special_tokens=True).input_ids
        c = tokenizer(completion, add_special_tokens=False).input_ids
        eos_id = tokenizer.eos_token_id
        if eos_id is not None and (not c or c[-1] != eos_id):
            c = c + [eos_id]
        ids = (p + c)[:seq_len]
        labels = ([-100] * len(p) + c)[:seq_len]
        return ids, labels

    while True:
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            enc = [encode(*examples[i]) for i in batch]
            maxlen = max(len(ids) for ids, _ in enc)
            input_ids, labels, attn = [], [], []
            for ids, lab in enc:
                pad = maxlen - len(ids)
                input_ids.append(ids + [pad_id] * pad)
                labels.append(lab + [-100] * pad)
                attn.append([1] * len(ids) + [0] * pad)
            yield (
                torch.tensor(input_ids, device=device),
                torch.tensor(labels, device=device),
                torch.tensor(attn, device=device),
            )
