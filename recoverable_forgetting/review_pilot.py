"""Unfiltered, one-seed external-validity pilots, followed by the scoring audit."""
import argparse
import dataclasses
import logging
from pathlib import Path
from .config import ExperimentConfig
from .realknow_memory import run_realknow_interaction, interaction_result_path
from .review_followup import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["full1b", "gsm8k"], required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = ExperimentConfig.from_yaml("configs/realknow_llama3b_interaction.yaml")
    kw = dict(cfg.method_kwargs)
    kw["cm_restudy_budgets"] = [2, 4, 8, 16, 32]
    cfg = dataclasses.replace(cfg, name="review_" + args.kind, seed=59,
        output_dir="results/recoverable_forgetting/review_20260907_" + args.kind,
        method_kwargs=kw)
    if args.kind == "full1b":
        cfg = dataclasses.replace(cfg, model_name="meta-llama/Llama-3.2-1B",
                                  finetune_mode="full", lr=5e-5,
                                  gradient_checkpointing=True)
    else:
        cfg = dataclasses.replace(cfg, task="review_gsm8k", max_new_tokens=256)
    run_realknow_interaction(cfg)
    source = interaction_result_path(cfg)
    run(source, Path(cfg.output_dir) / "scoring_audit_seed59.json", [2, 4, 8, 16, 32])
