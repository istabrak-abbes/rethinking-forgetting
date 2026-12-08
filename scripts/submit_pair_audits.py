"""Preflight every headline pair; explicit --submit launches one bounded array."""
import argparse
import json
import subprocess
from pathlib import Path

from recoverable_forgetting.analysis.realknow_figure import PRETRAINED_SEEDS, RANDOMIZED_SEEDS
from recoverable_forgetting.review_pair_audit import preflight


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--dependency", help="Slurm dependency; gates compute without selecting outcomes")
    args = parser.parse_args()
    root = Path.cwd()
    out = root / "results/recoverable_forgetting/review_20260908_pairs"
    manifest = []
    for family, seeds in (("realknow_llama3b", PRETRAINED_SEEDS),
                          ("realknow_llama3b_randomized", RANDOMIZED_SEEDS)):
        directory = root / "results/recoverable_forgetting" / family / "realknow_memory"
        for seed in seeds:
            pair = []
            for branch in ("acquired", "novice"):
                matches = list(directory.glob(f"*__realknow_{branch}_seed{seed}.json"))
                if len(matches) != 1:
                    raise ValueError((family, seed, branch, matches))
                pair.append(matches[0])
            preflight(*pair)
            manifest.append({"source": str(pair[0]), "novice_source": str(pair[1]),
                             "output": str(out / family / f"seed{seed}.json")})
    print(f"Validated {len(manifest)} pairs with identical saved adapters and complete sources.", flush=True)
    if not args.submit:
        return
    record = out / "submission.json"
    manifest_path = out / "manifest.json"
    if record.exists() or manifest_path.exists():
        raise FileExistsError("inspect prior submission; refusing duplicate jobs")
    out.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    cmd = ["sbatch", "--parsable", f"--array=0-{len(manifest)-1}%2",
           f"--export=ALL,MANIFEST={manifest_path}"]
    if args.dependency:
        cmd.append(f"--dependency={args.dependency}")
    cmd.append("scripts/_review_pair_audit_job.sh")
    job = subprocess.check_output(cmd, text=True).strip()
    record.write_text(json.dumps({"job_id": job, "command": cmd,
        "purpose": "strict scoring of all headline/randomized seeds; no result-based selection"}, indent=2))
    print("Submitted", job, flush=True)


if __name__ == "__main__":
    main()
