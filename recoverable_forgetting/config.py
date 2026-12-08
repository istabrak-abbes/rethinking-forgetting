"""Experiment configuration.

A single ``ExperimentConfig`` captures one cell of the experiment grid from the
proposal (one base model x one method x one probe set x decoder settings).  It
is a plain dataclass so it serialises cleanly to/from YAML and JSON and can be
constructed on the command line.

Grid axes (proposal Section 5)::

    base model     -> model_name
    old ability    -> probes
    new task       -> task
    fine-tune      -> method (+ method_kwargs)
    decoder        -> decode_budgets, deploy_temperature
    recovery       -> temperature_grid, calib_fraction
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


def _default_budgets() -> List[int]:
    # Decode budgets N for the PF(N) curve (proposal Fig. 2).
    return [1, 10, 100, 1000]


def _default_temp_grid() -> List[float]:
    # Per-input temperature sweep grid for the recovery operator T*(x').
    # Extends to 5.0: post-SFT models are over-confident, so the likelihood
    # peak (which softens them) can sit well above T=1.
    fine = [round(0.05 * i, 2) for i in range(1, 40)]   # 0.05 .. 1.95
    coarse = [round(2.0 + 0.25 * i, 2) for i in range(0, 13)]  # 2.0 .. 5.0
    return fine + coarse


@dataclass
class ExperimentConfig:
    # --- identity -------------------------------------------------------
    name: str = "mvp"
    seed: int = 42

    # --- base model -----------------------------------------------------
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    # Optional Hugging Face revision. This is a load-bearing experimental axis
    # for controlled pretraining-history studies (for example, OLMo's public
    # token-indexed intermediate checkpoints).
    model_revision: Optional[str] = None
    # Execute model/tokenizer loader code shipped by the model repository.
    # Keep false by default; enable explicitly for audited repositories such as
    # allenai/OLMo-1B, whose public intermediate revisions require it.
    trust_remote_code: bool = False
    dtype: str = "bfloat16"
    attn_impl: str = "sdpa"  # "flash_attention_2" on capable nodes

    # --- old-ability probes (held-out evals the base already passes) ----
    probes: List[str] = field(default_factory=lambda: ["mmlu_stem", "arc_easy"])
    n_probe_examples: int = 256
    calib_fraction: float = 0.5  # split for choosing T*(x') vs evaluating it
    # Forgetting is only defined on abilities the base actually had: restrict
    # the decomposition to probes the base answers correctly (greedy).
    filter_base_correct: bool = True
    # Prompt formatting for the probes. Default off -> classic zero-shot cloze
    # ("...Answer:"), comparable to the CL-forgetting literature. When on, apply
    # the model's chat template (with thinking disabled for Qwen3-style models).
    use_chat_template: bool = False
    enable_thinking: bool = False

    # --- new task -------------------------------------------------------
    task: str = "gsm8k"           # registered new-task corpus
    n_train_examples: int = 2048
    seq_len: int = 1024

    # --- fine-tune method ----------------------------------------------
    method: str = "sft"           # sft | sft_smooth | grpo | grpo_kl | replay
    method_kwargs: Dict[str, Any] = field(default_factory=dict)
    # "lora": train an adapter (base = adapter-disabled, memory efficient,
    #         feasible at 7-8B). "full": full fine-tuning (small models only).
    finetune_mode: str = "lora"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    # PEFT accepts either an explicit module-name list or "all-linear".
    lora_target_modules: Optional[Union[List[str], str]] = None
    n_train_steps: int = 500
    lr: float = 1e-5
    batch_size: int = 4
    grad_accum: int = 1
    gradient_checkpointing: bool = False
    # Stop fine-tuning once the new-task accuracy reaches this (matched
    # plasticity across methods, proposal Section 5 protocol). None = run all
    # steps.
    target_new_task_acc: Optional[float] = None

    # --- decoder / recovery --------------------------------------------
    deploy_temperature: float = 1.0
    decode_budgets: List[int] = field(default_factory=_default_budgets)
    temperature_grid: List[float] = field(default_factory=_default_temp_grid)
    max_new_tokens: int = 256
    eval_samples_per_probe: int = 8  # Monte-Carlo samples for generative probes
    # Generation micro-batch: draw n completions in chunks of this size so the
    # transient KV cache stays bounded (long few-shot prompts x large n otherwise
    # OOM a single forward). Lower for big models / long prompts on 40GB cards.
    gen_batch_size: int = 8
    # Open-generation eval: measure accuracy by actually sampling completions and
    # checking the produced answer, instead of closed-set renormalisation over MC
    # choices. Required to see PERMANENT (support-evicted) forgetting -- closed-set
    # softmax over the choices masks it. T*(x') is still fit analytically.
    open_generation: bool = False
    open_max_new_tokens: int = 16  # short: MC answers are a letter/number

    # --- sampling-recovery suite (the Leak@k test) ----------------------
    # After fine-tuning, draw many samples per probe across temperature/nucleus
    # settings and ask: does ANY sampler recover the correct output within budget?
    # The fraction that NO sampler recovers = support-eviction floor (vs Leak@k's
    # "you can always sample it back").
    recovery_suite: bool = False
    recovery_n_samples: int = 128
    recovery_temps: List[float] = field(default_factory=lambda: [1.0, 1.5, 2.0])
    recovery_top_p: float = 1.0
    recovery_max_probes: int = 256  # subsample base-known probes for tractability
    # PROMPT-based recovery operators (the format-vs-support test): if a few-shot
    # prompt or a re-instruction (format hint) recovers a "sampling-evicted"
    # answer, it was format forgetting, not support eviction. True support
    # eviction = survives sampling AND prompt operators.
    recovery_prompt_ops: bool = True
    recovery_n_shot: int = 5         # in-context demos for the few-shot operator
    recovery_prompt_temp: float = 1.0  # temperature for the prompt-operator samples
    # continual: after the full sequence, decompose each forgotten task's drop
    # into sampling-recoverable / format-recoverable / truly-evicted (Mapping B).
    # Only discrete-answer tasks are decomposed (free-form rouge/editsim skipped).
    recovery_on_forgotten: bool = False
    # token budget for the few-shot prefix in the recovery decomposition; demos
    # are dropped until it fits, bounding the KV cache on long-context probes.
    recovery_max_prompt_tokens: int = 1024

    # --- forgetting predictor (predict.py) ------------------------------
    n_predict_train: int = 256       # new-task points used to estimate the kernel mean
    predict_proj_dim: int = 131072   # random LoRA-coordinate subset for the kernel
    predict_group_size: int = 8      # rollouts per prompt for the GRPO advantage
    # Early-kernel variant (P6): measure the NTK after this many warmup steps
    # instead of at the base model. 0 = base kernel. Helps when heavy fine-tuning
    # leaves the base model's linear regime (Spearman collapses with the base
    # kernel); the kernel is then taken around the warmed point and predicts the
    # *remaining* trajectory.
    predict_kernel_warmup_steps: int = 0

    # --- io -------------------------------------------------------------
    output_dir: str = "results/recoverable_forgetting"
    cache_finetuned: bool = True  # reuse adapter/checkpoint across decoders
    # checkpointing: save the adapter after training; on re-run, load it and skip
    # training (decouples eval from training; enables continual resume).
    checkpoint: bool = True
    resume: bool = True

    # --- wandb ----------------------------------------------------------
    wandb_mode: str = "offline"   # online | offline | disabled
    wandb_project: str = "recoverable-forgetting"
    wandb_entity: Optional[str] = None
    wandb_tags: List[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    @property
    def slug(self) -> str:
        model = self.model_name.split("/")[-1].lower()
        revision = ""
        if self.model_revision:
            revision = "__" + self.model_revision.replace("/", "_").lower()
        return f"{model}{revision}/{self.task}_{self.method}_seed{self.seed}"

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        fields = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - fields
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        import yaml  # local import: keep yaml optional for unit tests

        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
