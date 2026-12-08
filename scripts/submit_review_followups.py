"""Validate explicit old checkpoints, then submit bounded review follow-ups.

Run from repository root with project Python. Defaults to preflight only.
Submission is opt-in, and refuses to duplicate an existing submission record.
"""
import argparse
import json
import subprocess
from pathlib import Path

from recoverable_forgetting.config import ExperimentConfig
from recoverable_forgetting.checkpoint import ckpt_dir, has_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    results = root / "results/recoverable_forgetting"
    out = results / "review_20260907"
    families = [
        ("realknow_llama3b_interaction", "realknow_interaction", [42, 43, 44, 46, 47, 48, 49]),
        ("realknow_qwen1p7b_interaction_strong_b800", "realknow_interaction", [42, 43, 44, 46, 47, 48, 49]),
        ("semantic_holdout_llama3b", "semantic_holdout", [1, 2, 3, 4, 5, 42, 43]),
    ]
    manifest = []
    for family, kind, seeds in families:
        for seed in seeds:
            matches = list((results / family / kind).glob(f"*seed{seed}.json"))
            if len(matches) != 1:
                raise ValueError((family, seed, matches))
            source = matches[0]
            original = json.loads(source.read_text())
            cfg = ExperimentConfig.from_dict(original["config"])
            checkpoint = ckpt_dir(cfg, kind + "_postB")
            if not has_checkpoint(checkpoint):
                raise FileNotFoundError(checkpoint)
            if not original.get("restudy"):
                raise ValueError(f"incomplete source: {source}")
            manifest.append({"source": str(source), "output": str(out / family / f"seed{seed}.json")})
    print(f"Preflight passed: {len(manifest)} complete sources and saved checkpoints.")
    if not args.submit:
        return
    record = out / "submission.json"
    if record.exists():
        raise FileExistsError(f"Submission record already exists: {record}")
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Inspect prior submission attempt: {manifest_path}")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    jobs = []
    def submit(arguments, description):
        job = subprocess.check_output(["sbatch", "--parsable", *arguments], text=True).strip()
        jobs.append({"job_id": job, "description": description, "arguments": arguments})
        record.write_text(json.dumps(jobs, indent=2))
        print(description, job, flush=True)
    submit([f"--array=0-{len(manifest)-1}%2", f"--export=ALL,MANIFEST={manifest_path}",
            "scripts/_review_audit_job.sh"], "21-seed audit; at most two simultaneous GPUs")
    for kind in ("full1b", "gsm8k"):
        submit([f"--export=ALL,KIND={kind}", "scripts/_review_pilot_job.sh"],
               f"Unfiltered {kind} external-validity pilot, seed 59, plus scoring audit")


if __name__ == "__main__":
    main()
