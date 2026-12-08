"""NTK machinery for the controlled model: parameter gradients and the kernel."""

from __future__ import annotations

from typing import List

import torch


def flat_grad_logp(model, x: torch.Tensor, y: int) -> torch.Tensor:
    """Flattened parameter gradient of log pi(y|x): a vector in R^P."""
    model.zero_grad(set_to_none=True)
    lp = model.logprob(x, y)
    grads = torch.autograd.grad(lp, list(model.parameters()), retain_graph=False)
    return torch.cat([g.reshape(-1) for g in grads])


def grad_matrix(model, xs: List[torch.Tensor], ys: List[int]) -> torch.Tensor:
    """[n, P] matrix of grad-log-pi vectors for a set of (x, y) points."""
    return torch.stack([flat_grad_logp(model, x, y) for x, y in zip(xs, ys)])


def ntk(G_a: torch.Tensor, G_b: torch.Tensor) -> torch.Tensor:
    """Kernel matrix k[i,j] = G_a[i] . G_b[j]."""
    return G_a @ G_b.T


def predicted_delta_logp_sft(G_train: torch.Tensor, G_probe: torch.Tensor,
                             eta: float) -> torch.Tensor:
    """One-step SFT prediction: Delta log pi(probe) = eta * sum_train k(train, probe).

    The MEAN of the kernel over training targets (A=1) -- this is what drives
    off-target probe logits down.  Returned per probe (>0 means the SFT update
    *raises* that probe's logprob; the predicted forgetting is its negative on
    probes whose target differs from training).
    """
    K = ntk(G_train, G_probe)          # [n_train, n_probe]
    return eta * K.sum(dim=0)          # [n_probe]


def predicted_delta_logp_grpo(G_samples: torch.Tensor, advantages: torch.Tensor,
                              G_probe: torch.Tensor, eta: float) -> torch.Tensor:
    """One-step GRPO prediction: Delta log pi(probe) = eta * E_sample[A * k].

    With mean-zero ``advantages`` this is a COVARIANCE between the advantage and
    the kernel alignment -- bounded, the source of GRPO's recoverability.
    """
    K = ntk(G_samples, G_probe)        # [n_samples, n_probe]
    return eta * (advantages.unsqueeze(1) * K).mean(dim=0)  # [n_probe]
