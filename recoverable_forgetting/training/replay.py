"""Replay reference method: SFT interleaved with a buffer of old-ability data.

The classic continual-learning baseline.  In the proposal's predicted table it
is the reference with low raw drop and retained greedy accuracy -- it prevents
forgetting by rehearsing the old ability rather than by being recoverable.

The replay buffer is drawn from the probe-style ability so it directly opposes
eviction.  Mixed in at ratio ``replay_ratio`` of each batch.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple

from ..data.probes import load_probes
from ..data.tasks import NewTask
from .base import METHODS, FineTuner
from ._batching import iter_sft_batches


@METHODS.register("replay")
class ReplayTrainer(FineTuner):
    def fit(self, model, tokenizer, task: NewTask) -> Dict[str, Any]:
        import torch
        import torch.nn.functional as F

        cfg = self.cfg
        ratio = float(self.kwargs.get("replay_ratio", 0.25))
        buffer_probe = self.kwargs.get("replay_probe", "arithmetic")
        buffer_n = int(self.kwargs.get("replay_n", 512))

        replay_examples = self._buffer_examples(buffer_probe, buffer_n, cfg.seed)
        mixed = self._mix(task.sft_examples, replay_examples, ratio, cfg.seed)

        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        model.train()
        opt = self._optimizer(model)
        device = next(model.parameters()).device
        batches = iter_sft_batches(
            mixed, tokenizer, cfg.seq_len, cfg.batch_size, device, cfg.seed
        )

        losses = []
        opt.zero_grad()
        for step in range(cfg.n_train_steps):
            input_ids, labels, attn = next(batches)
            logits = model(input_ids=input_ids, attention_mask=attn).logits
            sl = logits[:, :-1].reshape(-1, logits.size(-1))
            tl = labels[:, 1:].reshape(-1)
            loss = F.cross_entropy(sl.float(), tl, ignore_index=-100)
            (loss / cfg.grad_accum).backward()
            if (step + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            losses.append(float(loss.detach()))
            save_every = int(self.kwargs.get("save_ckpt_every", 0))
            if save_every and (step + 1) % save_every == 0 \
                    and (step + 1) < cfg.n_train_steps:
                from .. import checkpoint as ckpt
                ckpt.save(model, ckpt.ckpt_dir(cfg, f"step_{step + 1}"))

        model.eval()
        return {
            "method": cfg.method,
            "replay_ratio": ratio,
            "replay_probe": buffer_probe,
            "steps": cfg.n_train_steps,
            "final_loss": losses[-1] if losses else None,
        }

    def _buffer_examples(self, probe: str, n: int, seed: int) -> List[Tuple[str, str]]:
        items = load_probes(probe, n=n, seed=seed + 999)
        return [(it.prompt, it.gold) for it in items]

    def _mix(self, task_ex, replay_ex, ratio, seed) -> List[Tuple[str, str]]:
        rng = random.Random(seed)
        n_replay = int(ratio * len(task_ex))
        sample = [rng.choice(replay_ex) for _ in range(n_replay)] if replay_ex else []
        mixed = list(task_ex) + sample
        rng.shuffle(mixed)
        return mixed
