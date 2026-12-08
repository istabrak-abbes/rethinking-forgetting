"""FineTuner interface and method registry."""

from __future__ import annotations

import abc
from typing import Any, Dict, Optional

from ..config import ExperimentConfig
from ..data.tasks import NewTask
from ..registry import Registry

METHODS: Registry = Registry("methods")


class FineTuner(abc.ABC):
    """Turn a base causal-LM into a fine-tuned one on ``task``.

    Implementations should mutate/return a model on the same device as the
    input.  They receive the live HF model + tokenizer (not a ``ModelWrapper``)
    so they can train; the pipeline wraps the result for measurement.
    """

    def __init__(self, cfg: ExperimentConfig, **kwargs: Any):
        self.cfg = cfg
        self.kwargs = {**cfg.method_kwargs, **kwargs}

    @abc.abstractmethod
    def fit(self, model, tokenizer, task: NewTask) -> Dict[str, Any]:
        """Fine-tune ``model`` in place. Return a metrics dict (loss, steps,
        final new-task accuracy, ...)."""

    # convenience shared by trainers ------------------------------------
    def _optimizer(self, model):
        import torch

        beta1 = float(self.kwargs.get("adam_beta1", 0.9))
        beta2 = float(self.kwargs.get("adam_beta2", 0.999))
        eps = float(self.kwargs.get("adam_eps", 1e-8))
        weight_decay = float(self.kwargs.get("weight_decay", 0.01))
        return torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=self.cfg.lr,
            betas=(beta1, beta2),
            eps=eps,
            weight_decay=weight_decay,
        )

    def _maybe_stop(self, new_task_acc: Optional[float]) -> bool:
        tgt = self.cfg.target_new_task_acc
        return tgt is not None and new_task_acc is not None and new_task_acc >= tgt


def build_method(cfg: ExperimentConfig, **kwargs) -> FineTuner:
    cls = METHODS.get(cfg.method)
    return cls(cfg, **kwargs)
