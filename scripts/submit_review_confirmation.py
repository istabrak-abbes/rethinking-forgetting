"""Preflight the frozen pilot gate; submit five untouched seeds only on --submit."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from recoverable_forgetting.review_confirmation import CONFIRMATION_SEEDS, eligibility


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path)
    parser.add_argument("--dependency", required=True,
                        help="Slurm dependency preserving the current four-GPU experiment cap")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    pilot = json.loads(args.pilot.read_text())
    decision = eligibility(pilot)
    print(json.dumps(decision, indent=2))
    if args.calibration_manifest:
        from recoverable_forgetting.review_gsm_calibration import select
        selection = select(args.calibration_manifest)["selected"]
        if selection is None or Path(selection["result"]).resolve() != args.pilot.resolve():
            raise ValueError("pilot must be the shallowest eligible calibration result")
    elif pilot["config"]["n_train_steps"] != 400:
        raise ValueError("calibrated recipes require the complete calibration manifest")
    if not args.submit or not decision["eligible"]:
        return
    out = Path("results/recoverable_forgetting/review_20260908_gsm8k_confirmation").resolve()
    manifest_path, record_path = out / "manifest.json", out / "submission.json"
    if manifest_path.exists() or record_path.exists():
        raise FileExistsError("Inspect previous confirmation submission before retrying")
    manifest = {"pilot": str(args.pilot.resolve()),
                "pilot_sha256": hashlib.sha256(args.pilot.read_bytes()).hexdigest(),
                "eligibility": decision,
                "runs": [{"seed": seed, "output_dir": str(out)} for seed in CONFIRMATION_SEEDS]}
    if args.calibration_manifest:
        manifest["calibration_manifest"] = str(args.calibration_manifest.resolve())
    out.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    command = ["sbatch", "--parsable", "--array=0-4%2", f"--dependency={args.dependency}",
               f"--export=ALL,MANIFEST={manifest_path}", "scripts/_review_confirmation_job.sh"]
    job = subprocess.check_output(command, text=True).strip()
    record_path.write_text(json.dumps({"job_id": job, "command": command}, indent=2) + "\n")
    print("Submitted confirmation:", job)


if __name__ == "__main__":
    main()
