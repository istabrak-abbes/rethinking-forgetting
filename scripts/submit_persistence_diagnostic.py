"""Freeze a new grid before submission; never reuse an existing output root."""
import argparse
import subprocess
from pathlib import Path
from recoverable_forgetting.persistence_diagnostic import make_manifest, atomic_json

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--submit", action="store_true")
    args = p.parse_args()
    manifest = make_manifest(args.root)
    if args.root.exists():
        raise FileExistsError("Inspect existing grid; refusing duplicate submission")
    path = args.root.resolve() / "manifest.json"
    atomic_json(path, manifest)
    print(path, "12 runs; max 2 concurrent GPUs", flush=True)
    if args.submit:
        cmd = ["sbatch", "--parsable", "--array=0-11%2",
               f"--export=ALL,MANIFEST={path}", "scripts/_persistence_diagnostic_job.sh"]
        job = subprocess.check_output(cmd, text=True).strip()
        atomic_json(path.parent / "submission.json", {"job_id": job, "command": cmd})
        print("Submitted", job)
