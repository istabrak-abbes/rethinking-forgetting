"""Controlled mechanism model (proposal Section 7).

A small from-scratch transformer where the neural tangent kernel
``k_theta(x,y; x',y') = grad log pi(y|x) . grad log pi(y'|x')`` is directly
computable, so the master forgetting equation can be checked term by term:

    Delta log pi(y'|x') = eta * E_{(x,y)~mu}[ A(y|x) k_theta(...) ]

    SFT (mu=data, A=1)        -> a MEAN of the kernel   -> forgetting ~ O(t)
    GRPO (mu=pi, mean-zero A)  -> a COVARIANCE           -> forgetting ~ O(1)

and the cross-input alignment predicts which held-out probes are damaged (H5).
"""

from .model import TinyLM
from .run import run_mechanism

__all__ = ["TinyLM", "run_mechanism"]
