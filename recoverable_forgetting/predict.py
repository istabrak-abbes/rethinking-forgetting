"""Predicting forgetting before it happens.

The thesis: forgetting is first-order representation drift, forecastable from the
*base* model's neural tangent kernel in the space the fine-tune will move (LoRA
parameters) -- without running the fine-tune.

For an old-ability probe (x', y') and a fine-tune characterised by a sampling
distribution mu and a per-sample weight (advantage) A:

    F_hat(x', y') = - eta*T * E_{(x,y)~mu}[ A(x,y) * k0((x,y),(x',y')) ]
    k0(a, b)      = grad_W log pi(a)^T grad_W log pi(b)   (at the base weights)

  * SFT  (A = 1, mu = data)            -> a kernel MEAN      -> predicts eviction
  * GRPO (A = mean-zero advantage)     -> a kernel COVARIANCE -> predicts bounded

The kernel is taken in LoRA-parameter space: a zero-initialised adapter leaves the
forward pass unchanged (so logits are the base model's) but defines exactly the
directions fine-tuning will use.  Per-example gradients are sub-sampled to a fixed
random coordinate set (an unbiased dot-product estimator) so the kernel is cheap.

eta*T is an overall positive scale: it affects calibration, not the ranking of
which probes are forgotten, so we report rank correlation (Spearman) as the
primary predictive metric and fit a single scale for magnitude calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TrainPoint:
    prompt: str
    target: str       # the continuation whose logprob the update ascends
    advantage: float  # A(x,y): 1.0 for SFT; mean-zero reward-baseline for RL


class ForgettingPredictor:
    """NTK forgetting predictor in LoRA-parameter space at the base model."""

    def __init__(self, model, tokenizer, device="cuda", proj_dim: int = 1 << 17,
                 seed: int = 0):
        import torch

        self.model = model
        self.tok = tokenizer
        self.device = device
        self._torch = torch
        self.lora_params = [p for _, p in model.named_parameters() if p.requires_grad]
        if not self.lora_params:
            raise ValueError("model has no trainable (LoRA) params to define the kernel")
        total = sum(p.numel() for p in self.lora_params)
        g = torch.Generator().manual_seed(seed)
        k = min(proj_dim, total)
        # fixed random coordinate subset -> unbiased estimator of the full dot product
        self.idx = torch.randperm(total, generator=g)[:k].to(device)
        self.idx, _ = torch.sort(self.idx)
        self.total = total

    # -- per-example gradient of log pi(target | prompt) --------------------
    def _grad_vec(self, prompt: str, target: str):
        torch = self._torch
        p = self.tok(prompt, return_tensors="pt").input_ids
        c = self.tok(target, return_tensors="pt", add_special_tokens=False).input_ids
        ids = torch.cat([p, c], dim=1).to(self.device)
        for q in self.lora_params:
            if q.grad is not None:
                q.grad = None
        logits = self.model(input_ids=ids).logits[0]
        logp = torch.log_softmax(logits.float(), dim=-1)
        plen, clen = p.shape[1], c.shape[1]
        tok_lp = logp[plen - 1 + torch.arange(clen), c[0].to(self.device)]
        loss = tok_lp.sum()
        grads = torch.autograd.grad(loss, self.lora_params, retain_graph=False)
        flat = torch.cat([gr.reshape(-1) for gr in grads])
        return flat[self.idx].detach().to("cpu", torch.float32)

    def _grad_matrix(self, prompts: Sequence[str], targets: Sequence[str]):
        import torch

        vs = [self._grad_vec(pr, tg) for pr, tg in zip(prompts, targets)]
        return torch.stack(vs)  # [n, K] on cpu

    # -- the predictor ------------------------------------------------------
    def predict(self, probe_prompts: Sequence[str], probe_golds: Sequence[str],
                train: Sequence[TrainPoint], eta_T: float = 1.0):
        """Return F_hat per probe: predicted forgetting (>0 = predicted to drop)."""
        import torch

        Gp = self._grad_matrix(probe_prompts, probe_golds)          # [P, K]
        Gt = self._grad_matrix([t.prompt for t in train],
                               [t.target for t in train])           # [T, K]
        adv = torch.tensor([t.advantage for t in train], dtype=torch.float32)
        Kmat = Gt @ Gp.T                                            # [T, P]
        delta_logp = eta_T * (adv.unsqueeze(1) * Kmat).mean(dim=0)  # predicted Δlogπ
        return (-delta_logp).numpy()                                # forgetting = -Δlogπ


# --------------------------------------------------------------------------
# Validation: does the *pre-training* prediction match *post-training* reality?
# --------------------------------------------------------------------------
def gold_logprob(model, tokenizer, prompt: str, target: str, device,
                 disable_adapter: bool = False) -> float:
    """Teacher-forced sum log pi(target | prompt). Optionally with adapter off
    (the base policy) -- used to measure realised Δlogπ after fine-tuning."""
    import torch
    from contextlib import nullcontext

    ctx = model.disable_adapter() if (disable_adapter and hasattr(model, "disable_adapter")) else nullcontext()
    p = tokenizer(prompt, return_tensors="pt").input_ids
    c = tokenizer(target, return_tensors="pt", add_special_tokens=False).input_ids
    ids = torch.cat([p, c], dim=1).to(device)
    with torch.no_grad(), ctx:
        logits = model(input_ids=ids).logits[0]
    logp = torch.log_softmax(logits.float(), -1)
    plen, clen = p.shape[1], c.shape[1]
    tok = logp[plen - 1 + torch.arange(clen), c[0].to(device)]
    return float(tok.sum())


def correlations(pred: np.ndarray, measured: np.ndarray) -> dict:
    from .metrics import spearman

    pred = np.asarray(pred, float)
    measured = np.asarray(measured, float)
    out = {"spearman": spearman(pred, measured), "n": int(len(pred))}
    if pred.std() > 1e-12 and measured.std() > 1e-12:
        out["pearson"] = float(np.corrcoef(pred, measured)[0, 1])
        # single positive scale calibrating magnitude (least squares through 0)
        out["scale"] = float((pred @ measured) / (pred @ pred + 1e-12))
    else:
        out["pearson"] = float("nan")
        out["scale"] = float("nan")
    return out


# --------------------------------------------------------------------------
# Train-point construction: how the method weights the kernel.
# --------------------------------------------------------------------------
def build_train_points(cfg, model, tokenizer, task, device) -> List[TrainPoint]:
    """SFT/replay -> data targets with advantage 1 (kernel MEAN).
    GRPO -> base-policy rollouts with mean-zero advantage (kernel COVARIANCE)."""
    import random

    rng = random.Random(cfg.seed)
    if cfg.method in ("grpo", "grpo_kl"):
        prompts = task.rl_prompts
        idx = rng.sample(range(len(prompts)),
                         min(cfg.n_predict_train // cfg.predict_group_size + 1, len(prompts)))
        pts: List[TrainPoint] = []
        for i in idx:
            prompt = prompts[i]
            # rollouts from the BASE policy (adapter is still zero here)
            comps = _sample(model, tokenizer, prompt, cfg.predict_group_size,
                            device, max_new=cfg.open_max_new_tokens * 4)
            rewards = np.array([task.reward(prompt, c) for c in comps], float)
            adv = rewards - rewards.mean()
            for c, a in zip(comps, adv):
                pts.append(TrainPoint(prompt=prompt, target=" " + c, advantage=float(a)))
        return pts[: cfg.n_predict_train]
    # SFT family: gold targets, advantage 1
    ex = task.sft_examples
    idx = rng.sample(range(len(ex)), min(cfg.n_predict_train, len(ex)))
    return [TrainPoint(prompt=ex[i][0], target=ex[i][1], advantage=1.0) for i in idx]


def _sample(model, tokenizer, prompt, n, device, max_new=64):
    import torch

    enc = tokenizer(prompt, return_tensors="pt").to(device)
    enc.pop("token_type_ids", None)
    model.eval()
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0,
                             num_return_sequences=n, max_new_tokens=max_new,
                             pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)


def run_prediction_experiment(cfg, force: bool = False) -> dict:
    """Predict per-probe forgetting BEFORE training, then fine-tune and measure
    realised forgetting, and report how well the prediction held."""
    import json
    import logging
    import time
    from pathlib import Path

    import torch

    from .data.probes import load_probes
    from .data.tasks import load_task
    from .pipeline import build_models, _seed_everything
    from .training import build_method

    logger = logging.getLogger("recoverable_forgetting.predict")
    out_path = Path(cfg.output_dir) / f"predict/{cfg.slug}.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    t0 = time.time()
    _seed_everything(cfg.seed)
    probes = []
    for p in cfg.probes:
        probes.extend(load_probes(p, n=cfg.n_probe_examples, seed=cfg.seed))
    task = load_task(cfg.task, n=cfg.n_train_examples, seed=cfg.seed)

    base_w, ft_w, trainable, tok = build_models(cfg)  # LoRA attached, zero-init
    device = next(trainable.parameters()).device

    # formatted probe prompts + gold continuations
    def fmt(it):
        if cfg.use_chat_template and it.apply_chat:
            return ft_w.build_prompt(it.prompt, enable_thinking=cfg.enable_thinking)
        return it.prompt
    prompts = [fmt(it) for it in probes]
    golds = [it.gold for it in probes]

    import dataclasses

    # 1) base gold logπ (adapter disabled = base policy)
    base_lp = np.array([gold_logprob(trainable, tok, prompts[i], golds[i], device,
                                     disable_adapter=True) for i in range(len(probes))])

    # 1b) early-kernel variant (P6): warm up a few steps so the kernel is taken
    # around the warmed point and predicts the *remaining* trajectory.
    warmup = int(cfg.predict_kernel_warmup_steps)
    if warmup > 0:
        build_method(dataclasses.replace(cfg, n_train_steps=warmup)).fit(trainable, tok, task)
        ref_lp = np.array([gold_logprob(trainable, tok, prompts[i], golds[i], device)
                           for i in range(len(probes))])
    else:
        ref_lp = base_lp

    # 2) PREDICT forgetting from the (base or warmed) kernel
    train_points = build_train_points(cfg, trainable, tok, task, device)
    predictor = ForgettingPredictor(trainable, tok, device,
                                    proj_dim=cfg.predict_proj_dim, seed=cfg.seed)
    Fhat = predictor.predict(prompts, golds, train_points)
    logger.info("Predicted forgetting for %d probes from %d train points (warmup=%d)",
                len(probes), len(train_points), warmup)

    # 3) train the remaining steps
    remaining = max(cfg.n_train_steps - warmup, 0)
    if remaining > 0:
        build_method(dataclasses.replace(cfg, n_train_steps=remaining)).fit(trainable, tok, task)

    # 4) measure realised forgetting over the predicted interval (drop in gold logπ)
    post_lp = np.array([gold_logprob(trainable, tok, prompts[i], golds[i], device)
                        for i in range(len(probes))])
    measured = ref_lp - post_lp                 # forgetting over the predicted interval
    measured_total = base_lp - post_lp          # total drop from base (reported too)

    corr = correlations(Fhat, measured)
    logger.info("PREDICTION  spearman=%.3f pearson=%.3f (n=%d)",
                corr["spearman"], corr["pearson"], corr["n"])

    result = {
        "config": cfg.to_dict(),
        "correlations": corr,
        "kernel_warmup_steps": warmup,
        "n_train_points": len(train_points),
        "per_probe": [
            {"probe": probes[i].meta.get("probe", "?"),
             "F_hat": float(Fhat[i]), "measured": float(measured[i]),
             "measured_total": float(measured_total[i]),
             "base_logp": float(base_lp[i])}
            for i in range(len(probes))
        ],
        "wall_time_sec": time.time() - t0,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("Wrote %s", out_path)
    return result
