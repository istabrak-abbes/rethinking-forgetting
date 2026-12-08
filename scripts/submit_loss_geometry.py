"""Freeze and submit a read-only local loss-geometry audit."""
import argparse
import json
import subprocess
from pathlib import Path

from recoverable_forgetting.loss_geometry import prepare
from recoverable_forgetting.persistence_diagnostic import atomic_json, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    from recoverable_forgetting.loss_geometry import DEFAULT_OUTPUT, DEFAULT_SOURCE
    manifest = prepare(args.source or DEFAULT_SOURCE, args.output or DEFAULT_OUTPUT)
    print(manifest, flush=True)
    if args.submit:
        cmd = ["sbatch", "--parsable", "--array=0-11%2",
               f"--export=ALL,MANIFEST={manifest}",
               "scripts/_loss_geometry_job.sh"]
        job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
        summary_cmd = ["sbatch", "--parsable", f"--dependency=afterany:{job}",
                       f"--export=ALL,MANIFEST={manifest}",
                       "scripts/_loss_geometry_summary_job.sh"]
        summary = subprocess.check_output(summary_cmd, text=True).strip().split(";")[0]
        atomic_json(manifest.parent / "submission.json",
                    {"manifest_sha256": digest(manifest), "job_id": job,
                     "summary_job_id": summary, "command": cmd,
                     "summary_command": summary_cmd})
        print("Submitted array", job, "summary", summary, flush=True)


if __name__ == "__main__":
    main()
