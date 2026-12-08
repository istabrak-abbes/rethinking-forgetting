"""Checkpointing for LoRA adapters (and full models).

Two uses:
  1. Resume long runs (continual / TRACE 8-task) after preemption or timeout.
  2. Decouple training from evaluation: a re-run loads the saved adapter and
     skips fine-tuning, so decoder/recovery sweeps don't retrain the model.

Saves the PEFT adapter (small, ~MBs) via ``save_pretrained``; falls back to a
full state-dict for non-PEFT (full fine-tuning) models.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def has_checkpoint(path: str) -> bool:
    p = Path(path)
    return (p / "adapter_model.safetensors").exists() or \
           (p / "adapter_model.bin").exists() or (p / "full_state.pt").exists()


def save(model, path: str) -> None:
    """Save the adapter (PEFT) or a full state-dict, plus a done marker."""
    import torch

    Path(path).mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained") and hasattr(model, "peft_config"):
        model.save_pretrained(path)               # adapter only
    else:
        torch.save(model.state_dict(), os.path.join(path, "full_state.pt"))
    (Path(path) / "DONE").write_text("ok")


def load_into(model, path: str) -> bool:
    """Load saved weights into an existing model in place. Returns True on success."""
    import torch

    if not has_checkpoint(path):
        return False
    sft = os.path.join(path, "adapter_model.safetensors")
    binf = os.path.join(path, "adapter_model.bin")
    full = os.path.join(path, "full_state.pt")
    if os.path.exists(sft) or os.path.exists(binf):
        from peft import set_peft_model_state_dict
        if os.path.exists(sft):
            from safetensors.torch import load_file
            sd = load_file(sft)
        else:
            sd = torch.load(binf, map_location="cpu")
        set_peft_model_state_dict(model, sd)
    elif os.path.exists(full):
        model.load_state_dict(torch.load(full, map_location="cpu"), strict=False)
    return True


def ckpt_dir(cfg, suffix: str = "") -> str:
    base = os.path.join(cfg.output_dir, "checkpoints", cfg.slug.replace("/", "__"))
    return os.path.join(base, suffix) if suffix else base


# -- continual resume state (partial R matrix + step index) ----------------
def save_continual_state(path: str, state: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(state))


def load_continual_state(path: str):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None
