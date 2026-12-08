"""Submit the frozen two-depth development calibration behind the live pilot."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from recoverable_forgetting.review_gsm_calibration import DEPTHS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    results = Path("results/recoverable_forgetting").resolve()
    pilot_root = results / "review_20260907_gsm8k"
    pilot = pilot_root / "realknow_interaction/llama-3.2-3b__realknow_interaction_seed59.json"
    split = pilot_root / "realknow_memory/llama-3.2-3b__realknow_split_seed59.json"
    split_hash = hashlib.sha256(split.read_bytes()).hexdigest()
    out = results / "review_20260908_gsm8k_calibration"
    manifest = {"pilot": str(pilot), "split_sha256": split_hash,
        "protocol": "research-evaluations/gsm8k-calibration-2026-09-08.md",
        "runs": [{"depth": depth, "output_dir": str(out / f"b{depth}")} for depth in DEPTHS]}
    print("Calibration preflight: saved pilot split found; two fixed depths; one GPU maximum.")
    if not args.submit:
        return
    if (out / "manifest.json").exists() or (out / "submission.json").exists():
        raise FileExistsError("inspect existing calibration submission before retrying")
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    command = ["sbatch", "--parsable", "--array=0-1%1", "--dependency=afterany:10702518",
               f"--export=ALL,MANIFEST={manifest_path}", "scripts/_gsm_calibration_job.sh"]
    job = subprocess.check_output(command, text=True).strip()
    (out / "submission.json").write_text(json.dumps({"job_id": job, "command": command}, indent=2) + "\n")
    print("Submitted", job)


if __name__ == "__main__":
    main()
