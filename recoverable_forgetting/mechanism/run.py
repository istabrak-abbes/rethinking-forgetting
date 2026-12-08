"""The controlled mechanism experiment (proposal Section 7, H5).

Pipeline:
  1. Build a fixed input pool and a learnable ground-truth map f(x); pretrain
     TinyLM on it -- this is the "base" that passes the probes.
  2. From the SAME base checkpoint, fine-tune on a relabelled new task g(x):
       - SFT  (hard target g)
       - GRPO (verifier reward 1[y==g], mean-zero advantage)
     tracking probe forgetting (drop in log pi(f|x_probe)) over steps.
  3. Validate the master equation: the one-step measured Delta log pi(f|x_probe)
     matches the NTK prediction (a MEAN for SFT, a COVARIANCE for GRPO).
  4. H5: cross-input kernel alignment predicts which probes are damaged.

Everything runs on CPU in seconds.
"""

from __future__ import annotations

import random
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from ..metrics import spearman
from .model import TinyLM
from . import ntk


def _make_world(vocab, seq_len, n_inputs, seed):
    rng = random.Random(seed)
    inputs, seen = [], set()
    while len(inputs) < n_inputs:
        seq = tuple(rng.randrange(vocab) for _ in range(seq_len))
        if seq in seen:
            continue
        seen.add(seq)
        inputs.append(seq)
    # ground-truth f(x): learnable function of the first two tokens
    table = {(a, b): rng.randrange(vocab) for a in range(vocab) for b in range(vocab)}
    f = {seq: table[(seq[0], seq[1])] for seq in inputs}
    return inputs, f


def _x(seq, device="cpu"):
    return torch.tensor([seq], device=device)


def _pretrain(model, inputs, f, steps, lr, label_smoothing=0.1):
    # A little label smoothing keeps the base from collapsing onto razor-sharp
    # logits, which would shrink the NTK linearisation window to nothing and
    # make the one-step master-equation check fail numerically.
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X = torch.tensor(inputs)
    Y = torch.tensor([f[s] for s in inputs])
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(model(X), Y, label_smoothing=label_smoothing)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (model(X).argmax(-1) == Y).float().mean().item()
    return acc


def _probe_logp(model, probes, f):
    with torch.no_grad():
        lp = []
        for s in probes:
            lp.append(F.log_softmax(model(_x(s)), -1)[0, f[s]].item())
    return np.array(lp)


def _probe_acc(model, probes, f):
    with torch.no_grad():
        return float(np.mean([model(_x(s)).argmax(-1).item() == f[s] for s in probes]))


def run_mechanism(
    vocab: int = 24,
    seq_len: int = 6,
    n_inputs: int = 64,
    n_probe: int = 24,
    pretrain_steps: int = 400,
    pretrain_lr: float = 5e-3,
    ft_steps: int = 80,
    ft_lr: float = 5e-3,
    val_lr: float = 1e-3,
    group_size: int = 8,
    seed: int = 0,
) -> Dict:
    torch.manual_seed(seed)
    inputs, f = _make_world(vocab, seq_len, n_inputs, seed)
    rng = random.Random(seed)
    rng.shuffle(inputs)
    probes = inputs[:n_probe]
    train = inputs[n_probe:]
    # relabel new task: g(x) != f(x)
    g = {s: (f[s] + 1 + rng.randrange(vocab - 1)) % vocab for s in train}

    base = TinyLM(vocab=vocab, seq_len=seq_len, seed=seed)
    base_acc = _pretrain(base, inputs, f, pretrain_steps, pretrain_lr)
    base_state = {k: v.clone() for k, v in base.state_dict().items()}
    base_probe_logp = _probe_logp(base, probes, f)

    # ---- multi-step fine-tuning curves -------------------------------------
    sft_curve = _run_sft(base_state, train, g, probes, f, vocab, seq_len, seed,
                         ft_steps, ft_lr)
    grpo_curve = _run_grpo(base_state, train, g, probes, f, vocab, seq_len, seed,
                          ft_steps, ft_lr, group_size)

    # ---- master-equation validation (one *small* step from base) -----------
    # The first-order NTK prediction is exact only in the linear regime, so the
    # validation step uses a small eta independent of the ft_lr above.
    sft_val = _validate_sft(base_state, train, g, probes, f, vocab, seq_len, seed, val_lr)
    grpo_val = _validate_grpo(base_state, train, g, probes, f, vocab, seq_len, seed,
                             val_lr, group_size)

    return {
        "params": _count_params(base),
        "base_acc": base_acc,
        "base_probe_logp_mean": float(base_probe_logp.mean()),
        "sft": sft_curve,
        "grpo": grpo_curve,
        "validation": {"sft": sft_val, "grpo": grpo_val},
        "H5_alignment_spearman": sft_val["align_spearman"],
        "config": {
            "vocab": vocab, "seq_len": seq_len, "n_inputs": n_inputs,
            "n_probe": n_probe, "ft_steps": ft_steps, "ft_lr": ft_lr,
            "group_size": group_size, "seed": seed,
        },
    }


def _fresh(base_state, vocab, seq_len, seed):
    m = TinyLM(vocab=vocab, seq_len=seq_len, seed=seed)
    m.load_state_dict(base_state)
    return m


def _run_sft(base_state, train, g, probes, f, vocab, seq_len, seed, steps, lr):
    m = _fresh(base_state, vocab, seq_len, seed)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    X = torch.tensor(train)
    Y = torch.tensor([g[s] for s in train])
    base_lp = _probe_logp(m, probes, f)
    forget, acc, newacc = [], [], []
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(m(X), Y).backward()
        opt.step()
        forget.append(float((base_lp - _probe_logp(m, probes, f)).mean()))
        acc.append(_probe_acc(m, probes, f))
        with torch.no_grad():
            newacc.append(float((m(X).argmax(-1) == Y).float().mean()))
    return _curve_stats(forget, acc, newacc)


def _run_grpo(base_state, train, g, probes, f, vocab, seq_len, seed, steps, lr, G):
    m = _fresh(base_state, vocab, seq_len, seed)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    X = torch.tensor(train)
    base_lp = _probe_logp(m, probes, f)
    gen = torch.Generator().manual_seed(seed)
    forget, acc, newacc = [], [], []
    for _ in range(steps):
        opt.zero_grad()
        logits = m(X)                              # [n_train, vocab]
        probs = F.softmax(logits, -1)
        loss = 0.0
        rew_mean = []
        for i in range(len(train)):
            ys = torch.multinomial(probs[i], G, replacement=True, generator=gen)
            r = (ys == g[train[i]]).float()
            adv = r - r.mean()                     # mean-zero advantage
            lp = F.log_softmax(logits[i], -1)[ys]
            loss = loss - (adv.detach() * lp).mean()
            rew_mean.append(float(r.mean()))
        (loss / len(train)).backward()
        opt.step()
        forget.append(float((base_lp - _probe_logp(m, probes, f)).mean()))
        acc.append(_probe_acc(m, probes, f))
        newacc.append(float(np.mean(rew_mean)))
    return _curve_stats(forget, acc, newacc)


def _validate_sft(base_state, train, g, probes, f, vocab, seq_len, seed, lr):
    """One SFT step: predicted (NTK mean) vs measured Delta log pi(f|probe)."""
    m = _fresh(base_state, vocab, seq_len, seed)
    n = len(train)
    G_train = ntk.grad_matrix(m, [_x(s) for s in train], [g[s] for s in train])
    G_probe = ntk.grad_matrix(m, [_x(s) for s in probes], [f[s] for s in probes])
    # mean-reduced SGD step: theta += (lr/n) * sum_train grad log pi(g), so the
    # NTK prediction uses eta = lr / n.
    pred = ntk.predicted_delta_logp_sft(G_train, G_probe, eta=lr / n).detach().numpy()

    before = _probe_logp(m, probes, f)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    opt.zero_grad()
    F.cross_entropy(m(torch.tensor(train)),
                    torch.tensor([g[s] for s in train]), reduction="mean").backward()
    opt.step()
    measured = (_probe_logp(m, probes, f) - before)

    return {
        "pearson": _pearson(pred, measured),
        "spearman": spearman(pred, measured),
        # H5: does kernel alignment predict realized damage ranking?
        "align_spearman": spearman(-pred, -measured),
        "pred_mean": float(pred.mean()),
        "measured_mean": float(measured.mean()),
    }


def _validate_grpo(base_state, train, g, probes, f, vocab, seq_len, seed, lr, G):
    """One GRPO step: predicted (NTK covariance) vs measured Delta log pi."""
    m = _fresh(base_state, vocab, seq_len, seed)
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        probs = F.softmax(m(torch.tensor(train)), -1)

    samp_x, samp_y, advs = [], [], []
    for i, s in enumerate(train):
        ys = torch.multinomial(probs[i], G, replacement=True, generator=gen)
        r = (ys == g[s]).float()
        adv = r - r.mean()
        for j in range(G):
            samp_x.append(_x(s))
            samp_y.append(int(ys[j]))
            advs.append(float(adv[j]))
    G_samp = ntk.grad_matrix(m, samp_x, samp_y)
    G_probe = ntk.grad_matrix(m, [_x(s) for s in probes], [f[s] for s in probes])
    # objective is mean over the n*G samples and the step is mean-reduced over
    # n_train, so predicted_delta_logp_grpo (which averages over all samples)
    # matches the actual step with eta = lr.
    pred = ntk.predicted_delta_logp_grpo(
        G_samp, torch.tensor(advs), G_probe, eta=lr
    ).detach().numpy()

    before = _probe_logp(m, probes, f)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    opt.zero_grad()
    logits = m(torch.tensor(train))
    loss = 0.0
    k = 0
    for i, s in enumerate(train):
        ys = torch.tensor(samp_y[k:k + G])
        adv = torch.tensor(advs[k:k + G])
        k += G
        lp = F.log_softmax(logits[i], -1)[ys]
        loss = loss - (adv * lp).mean()
    (loss / len(train)).backward()
    opt.step()
    measured = (_probe_logp(m, probes, f) - before)

    return {
        "pearson": _pearson(pred, measured),
        "spearman": spearman(pred, measured),
        "pred_abs_mean": float(np.abs(pred).mean()),
        "measured_abs_mean": float(np.abs(measured).mean()),
    }


# -- small helpers ----------------------------------------------------------
def _curve_stats(forget: List[float], acc: List[float], newacc: List[float]) -> Dict:
    f = np.array(forget)
    steps = np.arange(1, len(f) + 1)
    # linear slope of forgetting vs steps; SFT ~ O(t) (slope>0), GRPO ~ O(1)
    slope = float(np.polyfit(steps, f, 1)[0]) if len(f) > 1 else 0.0
    return {
        "forgetting": forget,
        "probe_acc": acc,
        "new_task_acc": newacc,
        "slope_per_step": slope,
        "final_forgetting": float(f[-1]),
        "max_forgetting": float(f.max()),
    }


def _pearson(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
