"""Supervised fine-tuning: hard cross-entropy and the label-smoothing cure.

Hard SFT (``label_smoothing=0``) is the eviction-prone baseline: on a sharp
target it drives off-target logits down without bound (proposal Section 3),
leaving a permanent floor.  Label smoothing (H3) keeps an epsilon of mass on
every token, which prevents eviction and is predicted to collapse the floor at
matched plasticity.
"""

from __future__ import annotations

from typing import Any, Dict

from ..data.tasks import NewTask
from .base import METHODS, FineTuner
from ._batching import iter_sft_batches


class SFTSession:
    """A stateful SFT trajectory whose optimizer and data iterator persist.

    Calling ``train`` repeatedly is equivalent to one uninterrupted run. This
    is required when intermediate evaluations are scientific observations:
    reconstructing AdamW at every observation changes the training algorithm.
    """

    def __init__(
        self,
        model,
        tokenizer,
        task: NewTask,
        cfg,
        *,
        seed: int | None = None,
        label_smoothing: float = 0.0,
        optimizer=None,
        optimizer_kwargs: Dict[str, Any] | None = None,
    ):
        import torch

        self.model = model
        self.cfg = cfg
        self.label_smoothing = float(label_smoothing)
        self.device = next(model.parameters()).device
        self.batches = iter_sft_batches(
            task.sft_examples,
            tokenizer,
            cfg.seq_len,
            cfg.batch_size,
            self.device,
            cfg.seed if seed is None else seed,
        )
        okw = optimizer_kwargs or {}
        self.optimizer = optimizer or torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.lr,
            betas=(float(okw.get("adam_beta1", 0.9)),
                   float(okw.get("adam_beta2", 0.999))),
            eps=float(okw.get("adam_eps", 1e-8)),
            weight_decay=float(okw.get("weight_decay", 0.01)),
        )
        self.micro_steps = 0
        self.loss_history = []
        self.optimizer.zero_grad(set_to_none=True)

    def train(self, n_steps: int) -> Dict[str, Any]:
        import torch
        import torch.nn.functional as F

        self.model.train()
        losses = []
        for _ in range(int(n_steps)):
            input_ids, labels, attn = next(self.batches)
            logits = self.model(input_ids=input_ids, attention_mask=attn).logits
            sl = logits[:, :-1].reshape(-1, logits.size(-1))
            tl = labels[:, 1:].reshape(-1)
            loss = F.cross_entropy(
                sl.float(),
                tl,
                ignore_index=-100,
                label_smoothing=self.label_smoothing,
            )
            (loss / self.cfg.grad_accum).backward()
            self.micro_steps += 1
            if self.micro_steps % self.cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
            value = float(loss.detach())
            losses.append(value)
            self.loss_history.append(value)
        self.model.eval()
        return {
            "steps": int(n_steps),
            "total_steps": self.micro_steps,
            "final_loss": losses[-1] if losses else None,
            "mean_loss": sum(losses) / max(len(losses), 1),
        }


@METHODS.register("sft")
class SFTTrainer(FineTuner):
    label_smoothing: float = 0.0

    def fit(self, model, tokenizer, task: NewTask) -> Dict[str, Any]:
        cfg = self.cfg
        eps = float(self.kwargs.get("label_smoothing", self.label_smoothing))
        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        session = SFTSession(
            model,
            tokenizer,
            task,
            cfg,
            label_smoothing=eps,
            optimizer_kwargs=self.kwargs,
        )

        # periodic adapter snapshots (for the temporal-sampling recovery
        # operator): save every `save_ckpt_every` steps as step_<k>
        save_every = int(self.kwargs.get("save_ckpt_every", 0))

        done = 0
        while done < cfg.n_train_steps:
            chunk = min(
                save_every if save_every else cfg.n_train_steps,
                cfg.n_train_steps - done,
            )
            session.train(chunk)
            done += chunk
            if save_every and done % save_every == 0 \
                    and done < cfg.n_train_steps:
                from .. import checkpoint as ckpt
                ckpt.save(model, ckpt.ckpt_dir(cfg, f"step_{done}"))

        model.eval()
        losses = session.loss_history
        return {
            "method": cfg.method,
            "label_smoothing": eps,
            "steps": cfg.n_train_steps,
            "final_loss": losses[-1] if losses else None,
            "mean_loss": sum(losses) / max(len(losses), 1),
            "loss_history": losses,
        }


@METHODS.register("sft_smooth")
class SmoothedSFTTrainer(SFTTrainer):
    """SFT with label smoothing on by default (the one-line cure)."""

    label_smoothing: float = 0.1


@METHODS.register("sft_soft")
class SoftTargetSFTTrainer(FineTuner):
    """SFT toward the interpolated target q_a = (1-a)*pi_base + a*delta_y.

    Continuously controls target concentration at fixed semantics (the
    matched-KL phase-diagram axis): a=1 is hard SFT; small a moves the policy
    only slightly off base, so task accuracy and functional KL can be traded
    against each other and matched to on-policy runs.  Loss is the full-vocab
    cross-entropy -sum_v q_a(v) log pi(v) at the label positions only (few per
    example, so the float32 softmaxes stay small).  ``soft_alpha`` via
    method_kwargs.  Requires a PEFT model (base recovered via disable_adapter).
    """

    def fit(self, model, tokenizer, task: NewTask) -> Dict[str, Any]:
        import torch
        import torch.nn.functional as F

        cfg = self.cfg
        alpha = float(self.kwargs.get("soft_alpha", 0.3))
        if not hasattr(model, "disable_adapter"):
            raise SystemExit("sft_soft needs a LoRA/PEFT model (disable_adapter)")
        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        model.train()
        opt = self._optimizer(model)
        device = next(model.parameters()).device
        batches = iter_sft_batches(
            task.sft_examples, tokenizer, cfg.seq_len, cfg.batch_size, device, cfg.seed
        )
        save_every = int(self.kwargs.get("save_ckpt_every", 0))

        losses = []
        opt.zero_grad()
        for step in range(cfg.n_train_steps):
            input_ids, labels, attn = next(batches)
            logits = model(input_ids=input_ids, attention_mask=attn).logits
            sl = logits[:, :-1].reshape(-1, logits.size(-1))
            tl = labels[:, 1:].reshape(-1)
            keep = tl != -100
            with torch.no_grad(), model.disable_adapter():
                ref_logits = model(input_ids=input_ids, attention_mask=attn).logits
            rp = F.softmax(
                ref_logits[:, :-1].reshape(-1, ref_logits.size(-1))[keep].float(), dim=-1)
            q = (1.0 - alpha) * rp
            q[torch.arange(q.size(0), device=device), tl[keep]] += alpha
            lp = F.log_softmax(sl[keep].float(), dim=-1)
            loss = -(q * lp).sum(-1).mean()
            (loss / cfg.grad_accum).backward()
            if (step + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            losses.append(float(loss.detach()))
            if save_every and (step + 1) % save_every == 0 \
                    and (step + 1) < cfg.n_train_steps:
                from .. import checkpoint as ckpt
                ckpt.save(model, ckpt.ckpt_dir(cfg, f"step_{step + 1}"))

        model.eval()
        return {
            "method": cfg.method,
            "soft_alpha": alpha,
            "steps": cfg.n_train_steps,
            "final_loss": losses[-1] if losses else None,
            "mean_loss": sum(losses) / max(len(losses), 1),
            "loss_history": losses,
        }


@METHODS.register("sft_kl")
class KLSFTTrainer(FineTuner):
    """SFT with a KL(pi || pi_base) leash on the supervised positions.

    The strongest non-replay baseline from the RL-vs-SFT literature: it keeps
    the policy KL-close to the base the way on-policy updates implicitly do,
    while remaining plain supervised learning.  Requires a PEFT model (the
    frozen base is recovered with ``disable_adapter``).  ``kl_coef`` via
    method_kwargs; the KL is exact (full-vocab) at the label positions only,
    which are few, so the float32 softmaxes stay small.
    """

    def fit(self, model, tokenizer, task: NewTask) -> Dict[str, Any]:
        import torch
        import torch.nn.functional as F

        cfg = self.cfg
        beta = float(self.kwargs.get("kl_coef", 0.1))
        if not hasattr(model, "disable_adapter"):
            raise SystemExit("sft_kl needs a LoRA/PEFT model (disable_adapter)")
        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        model.train()
        opt = self._optimizer(model)
        device = next(model.parameters()).device
        batches = iter_sft_batches(
            task.sft_examples, tokenizer, cfg.seq_len, cfg.batch_size, device, cfg.seed
        )
        save_every = int(self.kwargs.get("save_ckpt_every", 0))

        losses, kls = [], []
        opt.zero_grad()
        for step in range(cfg.n_train_steps):
            input_ids, labels, attn = next(batches)
            logits = model(input_ids=input_ids, attention_mask=attn).logits
            sl = logits[:, :-1].reshape(-1, logits.size(-1))
            tl = labels[:, 1:].reshape(-1)
            loss_ce = F.cross_entropy(sl.float(), tl, ignore_index=-100)
            with torch.no_grad(), model.disable_adapter():
                ref_logits = model(input_ids=input_ids, attention_mask=attn).logits
            keep = tl != -100
            lp = F.log_softmax(sl[keep].float(), dim=-1)
            rp = F.log_softmax(
                ref_logits[:, :-1].reshape(-1, ref_logits.size(-1))[keep].float(), dim=-1)
            kl = (lp.exp() * (lp - rp)).sum(-1).mean()
            loss = loss_ce + beta * kl
            (loss / cfg.grad_accum).backward()
            if (step + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            losses.append(float(loss_ce.detach()))
            kls.append(float(kl.detach()))
            if save_every and (step + 1) % save_every == 0 \
                    and (step + 1) < cfg.n_train_steps:
                from .. import checkpoint as ckpt
                ckpt.save(model, ckpt.ckpt_dir(cfg, f"step_{step + 1}"))

        model.eval()
        return {
            "method": cfg.method,
            "kl_coef": beta,
            "steps": cfg.n_train_steps,
            "final_loss": losses[-1] if losses else None,
            "mean_loss": sum(losses) / max(len(losses), 1),
            "final_kl": kls[-1] if kls else None,
            "mean_kl": sum(kls) / max(len(kls), 1),
            "loss_history": losses,
            "kl_history": kls,
        }
