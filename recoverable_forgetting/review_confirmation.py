"""Frozen pre-restudy eligibility and untouched-seed GSM8K confirmation.

The gate deliberately never accesses restudy outcomes. Seed 59 is development;
all seeds 60--64 are retained, including failed acquisition/interference cases.
"""
import argparse
import dataclasses
import hashlib
import json
import logging
import math
from pathlib import Path
from .data import review_tasks  # register the review-only GSM8K task before training

CONFIRMATION_SEEDS = (60, 61, 62, 63, 64)


def eligibility(pilot):
    cfg = pilot["config"]
    if cfg["seed"] != 59 or cfg["task"] != "review_gsm8k":
        raise ValueError("expected the preregistered seed-59 GSM8K pilot")
    values = {"utility": float(pilot["b_task_acc"])}
    for target in ("A", "C"):
        for phase in ("A", "B"):
            values[f"post_{phase}_{target}"] = float(
                pilot[f"post_{phase}"][f"acquired_{target}"]["greedy"])
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values.values()):
        raise ValueError("invalid pre-restudy accuracy")
    checks = {"utility_at_least_0p10": values["utility"] >= .10}
    for target in ("A", "C"):
        checks[f"acquisition_{target}_at_least_0p75"] = values[f"post_A_{target}"] >= .75
        checks[f"drop_{target}_at_least_0p25"] = (
            values[f"post_A_{target}"] - values[f"post_B_{target}"] >= .25)
    return {"eligible": all(checks.values()), "checks": checks,
            "pre_restudy_measurements": values,
            "rule": "acceptance-cycle-2026-09-08.md; no restoration outcome accessed"}


def confirmation_config(pilot, seed, output_dir):
    from .config import ExperimentConfig
    if seed not in CONFIRMATION_SEEDS or not eligibility(pilot)["eligible"]:
        raise ValueError("ineligible confirmation recipe or seed")
    cfg = ExperimentConfig.from_dict(pilot["config"])
    kw = dict(cfg.method_kwargs)
    kw.pop("rk_stop_after_b", None)
    kw["cm_restudy_budgets"] = [2, 4, 8, 16, 32]
    return dataclasses.replace(cfg, seed=seed, name="review_gsm8k_confirmation",
                               output_dir=output_dir, method_kwargs=kw)


def run(manifest_path, index):
    from .realknow_memory import run_realknow_interaction, interaction_result_path
    from .review_followup import run as audit
    manifest = json.loads(manifest_path.read_text())
    entry = manifest["runs"][index]
    source = Path(manifest["pilot"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["pilot_sha256"]:
        raise ValueError("pilot artifact changed after eligibility decision")
    pilot = json.loads(source.read_text())
    if not eligibility(pilot)["eligible"]:
        raise ValueError("pilot did not meet frozen eligibility checks")
    if entry["seed"] not in CONFIRMATION_SEEDS:
        raise ValueError("seed outside frozen confirmation set")
    if manifest.get("calibration_manifest"):
        from .review_gsm_calibration import select
        selection = select(Path(manifest["calibration_manifest"]))["selected"]
        if selection is None or Path(selection["result"]).resolve() != source.resolve():
            raise ValueError("confirmation source is not the selected calibration depth")
    elif pilot["config"]["n_train_steps"] != 400:
        raise ValueError("deeper interference requires complete calibration selection")
    cfg = confirmation_config(pilot, entry["seed"], entry["output_dir"])
    run_realknow_interaction(cfg)
    audit(interaction_result_path(cfg), Path(cfg.output_dir) /
          f"scoring_audit_seed{cfg.seed}.json", [2, 4, 8, 16, 32])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    run(args.manifest, args.index)
