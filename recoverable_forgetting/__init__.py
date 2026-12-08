"""Recoverable vs Permanent Forgetting.

Implementation of the flagship study: *Most Catastrophic Forgetting Is
Recoverable* — separating PERMANENT (support) forgetting from SOFT
(temperature) forgetting, and the SFT-vs-on-policy-RL split.

Top-level decomposition (per probe set, under a sampling decoder)::

    (acc_base - acc_deploy) = (acc_base - acc_retemp) + (acc_retemp - acc_deploy)
       total forgetting    =     PERMANENT (floor)    +   SOFT (recoverable)

    rho = (acc_retemp - acc_deploy) / (acc_base - acc_deploy)   in [0, 1]
    PF  = permanent-forgetting rate (the irreducible residual)

The package is organised around four extensible registries so new models,
probes, tasks, fine-tuning methods and decoders can be added without touching
the orchestration code:

    recoverable_forgetting.data       -- probe sets + new-task corpora
    recoverable_forgetting.training   -- SFT / SFT+smoothing / GRPO / replay
    recoverable_forgetting.decode     -- greedy / sampling@N decoders
    recoverable_forgetting.mechanism  -- controlled NTK mean-vs-covariance probe
"""

from .registry import Registry

__all__ = ["Registry"]
__version__ = "0.1.0"
