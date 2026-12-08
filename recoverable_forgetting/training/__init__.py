"""Fine-tuning methods (proposal Section 5 "fine-tune method" axis).

All methods implement the ``FineTuner`` interface and register themselves in
``METHODS``.  The decomposition pipeline is method-agnostic: it asks a method to
turn a base model into a fine-tuned one, then measures forgetting.  Add a new
method by subclassing ``FineTuner`` and registering it -- nothing downstream
changes.

    sft        -- hard cross-entropy (the eviction-prone baseline)
    sft_smooth -- + label smoothing (the one-line cure, H3)
    grpo       -- on-policy RL with a verifier reward (the recoverable method)
    grpo_kl    -- GRPO + KL leash to the base policy
    replay     -- SFT + a replay buffer of old-ability data (reference)
    dpo        -- direct preference optimization (reference = policy at DPO start)
"""

from .base import METHODS, FineTuner, build_method
from . import sft as _sft  # noqa: F401  (register side effects)
from . import grpo as _grpo  # noqa: F401
from . import replay as _replay  # noqa: F401
from . import dpo as _dpo  # noqa: F401

__all__ = ["METHODS", "FineTuner", "build_method"]
