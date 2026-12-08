"""Self-contained GRPO (Group Relative Policy Optimization).

On-policy RL with a verifier reward and a group-normalised (mean-zero)
advantage.  By the master forgetting equation (proposal Section 3), a mean-zero
advantage makes the per-step change in an old output's log-prob a *covariance*
of the NTK rather than a *mean* -- bounded, no eviction -- which is why GRPO's
forgetting is predicted to be almost entirely recoverable.

This is a minimal but faithful implementation (REINFORCE with a group baseline,
optional KL leash to a frozen reference policy via the k3 estimator).  It is
intentionally backend-agnostic; to swap in TRL's ``GRPOTrainer`` just register
an alternative under a new method key -- the pipeline is unchanged.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List

from ..data.tasks import NewTask
from .base import METHODS, FineTuner


@METHODS.register("grpo")
class GRPOTrainer(FineTuner):
    kl_coef: float = 0.0

    def fit(self, model, tokenizer, task: NewTask) -> Dict[str, Any]:
        import torch
        import torch.nn.functional as F

        cfg = self.cfg
        G = int(self.kwargs.get("group_size", 8))
        kl_coef = float(self.kwargs.get("kl_coef", self.kl_coef))
        rl_max_new = int(self.kwargs.get("rl_max_new_tokens", 64))
        temp = float(self.kwargs.get("rollout_temperature", 1.0))
        clip_eps = float(self.kwargs.get("clip_eps", 0.2))   # PPO ratio clip
        # policy-gradient LR must be much smaller than a typical SFT LR; cap it so
        # heavy-LoRA configs (lr~3e-4) don't blow the policy up. Override via kwargs.
        lr = float(self.kwargs.get("lr", min(cfg.lr, 1e-5)))
        max_gnorm = float(self.kwargs.get("max_grad_norm", 0.5))
        device = next(model.parameters()).device

        ref_model = None
        ref_is_self = hasattr(model, "disable_adapter")
        if kl_coef > 0 and not ref_is_self:
            ref_model = copy.deepcopy(model).eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=lr)
        prompts = task.rl_prompts
        rng = torch.Generator(device="cpu").manual_seed(cfg.seed)

        reward_hist: List[float] = []
        kl_hist: List[float] = []
        for step in range(cfg.n_train_steps):
            pidx = torch.randint(
                0, len(prompts), (max(1, cfg.batch_size),), generator=rng
            ).tolist()
            batch_prompts = [prompts[i] for i in pidx]

            rollouts = []  # (ids, mask, old_logp, adv)
            for prompt in batch_prompts:
                comps, ids, mask = self._rollout(
                    model, tokenizer, prompt, G, temp, rl_max_new, device)
                rewards = torch.tensor(
                    [task.reward(prompt, c) for c in comps], device=device)
                reward_hist.append(float(rewards.mean()))
                adv = rewards - rewards.mean()
                std = rewards.std()
                if std > 1e-6:
                    adv = adv / (std + 1e-6)
                with torch.no_grad():                       # behaviour-policy logps
                    gs = max(1, int(self.kwargs.get("pg_micro_batch", 2)))
                    old_logp = torch.cat([
                        self._token_logprobs(model, ids[s:s + gs], mask[s:s + gs])[0]
                        for s in range(0, ids.shape[0], gs)])
                rollouts.append((ids, mask, old_logp, adv))

            opt.zero_grad()
            # Micro-batch the with-grad pass over the G rollouts: activations of a
            # full group forward (G x ~1k tokens, no grad checkpointing) OOM big
            # models on long-context tasks. Normalising every sub-batch by the
            # GROUP's total completion-token count makes the accumulated gradient
            # identical to the full-group computation.
            gsub = max(1, int(self.kwargs.get("pg_micro_batch", 2)))
            for ids, mask, old_logp, adv in rollouts:
                mtot = mask[:, 1:].float().sum().clamp(min=1)       # group normaliser
                kl_group = 0.0
                for s in range(0, ids.shape[0], gsub):
                    sl = slice(s, s + gsub)
                    logp, m = self._token_logprobs(model, ids[sl], mask[sl])
                    ratio = torch.exp(logp - old_logp[sl])
                    a = adv[sl].detach().unsqueeze(1)               # [g,1] broadcast
                    # PPO clipped surrogate (token-level), masked-mean over completion
                    surr = torch.minimum(ratio * a,
                                         torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * a)
                    loss = -(surr * m).sum() / mtot
                    if kl_coef > 0:
                        with torch.no_grad():
                            if ref_is_self:
                                with model.disable_adapter():
                                    ref_logp, _ = self._token_logprobs(model, ids[sl], mask[sl])
                            else:
                                ref_logp, _ = self._token_logprobs(ref_model, ids[sl], mask[sl])
                        diff = ref_logp - logp                      # k3 KL estimator
                        kl = ((torch.exp(diff) - diff - 1) * m).sum() / mtot
                        kl_group += float(kl.detach())
                        loss = loss + kl_coef * kl
                    (loss / len(rollouts)).backward()
                if kl_coef > 0:
                    kl_hist.append(kl_group)

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_gnorm)
            opt.step()
            save_every = int(self.kwargs.get("save_ckpt_every", 0))
            if save_every and (step + 1) % save_every == 0 \
                    and (step + 1) < cfg.n_train_steps:
                from .. import checkpoint as ckpt
                ckpt.save(model, ckpt.ckpt_dir(cfg, f"step_{step + 1}"))

        model.eval()
        n = max(len(reward_hist), 1)
        return {
            "method": cfg.method,
            "kl_coef": kl_coef,
            "group_size": G,
            "steps": cfg.n_train_steps,
            "mean_reward": sum(reward_hist) / n,
            "final_reward": reward_hist[-1] if reward_hist else None,
            "mean_kl": (sum(kl_hist) / len(kl_hist)) if kl_hist else None,
            "reward_history": reward_hist,
        }

    # -- helpers ------------------------------------------------------------
    def _rollout(self, model, tokenizer, prompt, G, temp, max_new, device):
        """Sample G completions; return (texts, full_ids[G,L], comp_mask[G,L])."""
        import torch

        # Cap the rollout prompt length: long-context TRACE tasks (meeting
        # summaries, code) otherwise make the [G, L, vocab] forward OOM on big
        # models. Left-truncate to keep the instruction/question at the end.
        max_ptok = int(self.kwargs.get("rl_max_prompt_tokens", 1024))
        enc = tokenizer(prompt, return_tensors="pt", truncation=True,
                        max_length=max_ptok).to(device)
        enc.pop("token_type_ids", None)
        plen = enc.input_ids.shape[1]
        model.eval()
        with torch.no_grad():
            out = model.generate(
                **enc,
                do_sample=True,
                temperature=temp,
                top_p=1.0,
                num_return_sequences=G,
                max_new_tokens=max_new,
                pad_token_id=tokenizer.pad_token_id,
            )
        model.train()
        texts = tokenizer.batch_decode(out[:, plen:], skip_special_tokens=True)
        # completion mask: 1 on generated (non-pad) positions
        mask = torch.zeros_like(out)
        mask[:, plen:] = (out[:, plen:] != tokenizer.pad_token_id).long()
        return texts, out, mask

    def _token_logprobs(self, model, ids, comp_mask):
        """Per-token log pi over completion positions; returns ([G, L-1], mask).

        Computes log pi(x_t) = logit_x_t - logsumexp(logits) directly instead of
        materialising a full [G, L, vocab] log-softmax tensor (float32 over a
        ~150k vocab is many GB on long sequences)."""
        import torch

        logits = model(input_ids=ids).logits[:, :-1].float()
        gathered = logits.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        tok_logp = gathered - torch.logsumexp(logits, dim=-1)
        return tok_logp, comp_mask[:, 1:].float()


@METHODS.register("grpo_kl")
class GRPOKLTrainer(GRPOTrainer):
    """GRPO with a KL leash to the base policy on by default."""

    kl_coef: float = 0.05
