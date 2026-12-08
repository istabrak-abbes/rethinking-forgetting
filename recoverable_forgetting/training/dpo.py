"""Direct Preference Optimization (Rafailov et al., 2023) as an interference method.

The reference policy is the model *at the start of DPO* (i.e. after factual
acquisition), not the base model.  Its log-probabilities are pre-computed for
every preference pair that training will visit, before the first update, so no
frozen copy is needed (works for LoRA and full fine-tuning alike).

Expects ``task.pref_examples``: list of (prompt, chosen, rejected).
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple

from ..data.tasks import NewTask
from .base import METHODS, FineTuner


def _encode_pair(tokenizer, prompt: str, response: str, seq_len: int, max_resp: int):
    p = tokenizer(prompt, add_special_tokens=True).input_ids
    r = tokenizer(response, add_special_tokens=False).input_ids[:max_resp]
    if tokenizer.eos_token_id is not None:
        r = r + [tokenizer.eos_token_id]
    p = p[-max(1, seq_len - len(r)):]            # left-truncate a long prompt
    ids = p + r
    mask = [0] * len(p) + [1] * len(r)            # score response tokens only
    return ids[:seq_len], mask[:seq_len]


def _seq_logps(model, batch: List[Tuple[List[int], List[int]]], pad_id: int, device):
    """Sum of response-token log-probs for each sequence in the batch."""
    import torch
    import torch.nn.functional as F

    L = max(len(i) for i, _ in batch)
    ids = torch.tensor([i + [pad_id] * (L - len(i)) for i, _ in batch], device=device)
    att = torch.tensor([[1] * len(i) + [0] * (L - len(i)) for i, _ in batch], device=device)
    msk = torch.tensor([m + [0] * (L - len(m)) for _, m in batch], device=device)
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    lp = torch.gather(F.log_softmax(logits, -1), 2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (lp * msk[:, 1:]).sum(-1)


@METHODS.register("dpo")
class DPOTrainer(FineTuner):
    def fit(self, model, tokenizer, task: NewTask) -> Dict[str, Any]:
        import torch
        import torch.nn.functional as F

        cfg = self.cfg
        pairs = getattr(task, "pref_examples", None)
        if not pairs:
            raise ValueError("DPO needs task.pref_examples")
        beta = float(self.kwargs.get("dpo_beta", 0.1))
        max_resp = int(self.kwargs.get("dpo_max_response_tokens", 256))
        device = next(model.parameters()).device
        pad = tokenizer.pad_token_id
        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()

        # deterministic visiting order, same convention as SFT (cycle + shuffle)
        rng = random.Random(cfg.seed)
        need = cfg.n_train_steps * cfg.batch_size
        order: List[int] = []
        while len(order) < need:
            idx = list(range(len(pairs))); rng.shuffle(idx); order.extend(idx)
        order = order[:need]
        enc = {}
        for i in set(order):
            p, c, r = pairs[i]
            enc[i] = (_encode_pair(tokenizer, p, c, cfg.seq_len, max_resp),
                      _encode_pair(tokenizer, p, r, cfg.seq_len, max_resp))

        # reference log-probs = policy at the start of DPO
        model.eval()
        ref = {}
        with torch.no_grad():
            uniq = sorted(enc)
            for s in range(0, len(uniq), 4):
                chunk = uniq[s:s + 4]
                lc = _seq_logps(model, [enc[i][0] for i in chunk], pad, device)
                lr_ = _seq_logps(model, [enc[i][1] for i in chunk], pad, device)
                for j, i in enumerate(chunk):
                    ref[i] = (float(lc[j]), float(lr_[j]))

        opt = self._optimizer(model)
        model.train()
        losses, accs, margins = [], [], []
        opt.zero_grad(set_to_none=True)
        for step in range(cfg.n_train_steps):
            idx = order[step * cfg.batch_size:(step + 1) * cfg.batch_size]
            pc = _seq_logps(model, [enc[i][0] for i in idx], pad, device)
            pr = _seq_logps(model, [enc[i][1] for i in idx], pad, device)
            rc = torch.tensor([ref[i][0] for i in idx], device=device)
            rr = torch.tensor([ref[i][1] for i in idx], device=device)
            logits = beta * ((pc - rc) - (pr - rr))
            loss = -F.logsigmoid(logits).mean()
            (loss / cfg.grad_accum).backward()
            if (step + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            accs.append(float((logits > 0).float().mean()))
            margins.append(float(logits.detach().mean() / beta))
        model.eval()
        k = max(1, len(losses) // 10)
        return {"method": "dpo", "steps": cfg.n_train_steps, "beta": beta,
                "final_loss": losses[-1], "mean_loss": sum(losses) / len(losses),
                "final_pref_acc": sum(accs[-k:]) / k, "final_margin": sum(margins[-k:]) / k,
                "loss_history": losses}
