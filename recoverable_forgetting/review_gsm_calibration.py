"""Two-depth development calibration, deliberately stopping before restoration."""
import argparse
import dataclasses
import hashlib
import json
import logging
import shutil
from pathlib import Path
from .data import review_tasks  # register the review-only GSM8K task before training
from .review_confirmation import eligibility

DEPTHS = (800, 1600)


def calibration_config(pilot, depth, output_dir):
    from .config import ExperimentConfig
    if depth not in DEPTHS:
        raise ValueError("depth outside the frozen calibration grid")
    if eligibility(pilot)["eligible"]:
        raise ValueError("this follow-up is only for the ineligible original pilot")
    cfg = ExperimentConfig.from_dict(pilot["config"])
    if cfg.n_train_steps != 400:
        raise ValueError("expected original 400-microbatch pilot")
    kw = dict(cfg.method_kwargs)
    kw["rk_stop_after_b"] = True
    return dataclasses.replace(cfg, name=f"review_gsm8k_calibration_b{depth}",
        n_train_steps=depth, output_dir=str(output_dir), method_kwargs=kw)


def run(manifest_path, index):
    from .config import ExperimentConfig
    from .realknow_memory import run_realknow_interaction, split_path, interaction_result_path
    manifest = json.loads(manifest_path.read_text())
    entry = manifest["runs"][index]
    source = Path(manifest["pilot"])
    if (manifest.get("pilot_sha256") and
            hashlib.sha256(source.read_bytes()).hexdigest() != manifest["pilot_sha256"]):
        raise ValueError("pilot result changed after the eligibility decision")
    pilot = json.loads(source.read_text())
    cfg = calibration_config(pilot, entry["depth"], entry["output_dir"])
    original_split = split_path(ExperimentConfig.from_dict(pilot["config"]))
    split_hash = hashlib.sha256(original_split.read_bytes()).hexdigest()
    if split_hash != manifest["split_sha256"]:
        raise ValueError("pilot item split changed after calibration was frozen")
    copied_split = split_path(cfg)
    copied_split.parent.mkdir(parents=True, exist_ok=True)
    if copied_split.exists():
        if hashlib.sha256(copied_split.read_bytes()).hexdigest() != split_hash:
            raise ValueError("different split already exists in calibration output")
    else:
        shutil.copyfile(original_split, copied_split)
    result = run_realknow_interaction(cfg)
    if result.get("status") != "interference_only" or result.get("restudy"):
        raise ValueError("calibration must stop before restoration")
    decision = {"status": "complete", "depth": entry["depth"],
        "result": str(interaction_result_path(cfg).resolve()),
        "pilot_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "split_sha256": split_hash, "eligibility": eligibility(result)}
    output = Path(entry["output_dir"]) / "decision.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    logging.info("calibration depth %d: %s", entry["depth"], decision["eligibility"])


def select(manifest_path):
    manifest = json.loads(manifest_path.read_text())
    if sorted(entry["depth"] for entry in manifest["runs"]) != list(DEPTHS):
        raise ValueError("incomplete or duplicate calibration grid")
    decisions = []
    for entry in manifest["runs"]:
        decision = json.loads((Path(entry["output_dir"]) / "decision.json").read_text())
        result = json.loads(Path(decision["result"]).read_text())
        if (decision["status"] != "complete" or result.get("restudy") or
                result.get("status") != "interference_only" or
                decision["depth"] != entry["depth"] or
                result["config"]["n_train_steps"] != entry["depth"]):
            raise ValueError("invalid pre-restudy decision")
        if eligibility(result) != decision["eligibility"]:
            raise ValueError("eligibility record disagrees with source")
        decisions.append(decision)
    eligible = [d for d in decisions if d["eligibility"]["eligible"]]
    return {"selected": min(eligible, key=lambda d: d["depth"]) if eligible else None,
            "decisions": decisions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.index is None:
        print(json.dumps(select(args.manifest), indent=2))
    else:
        run(args.manifest, args.index)
