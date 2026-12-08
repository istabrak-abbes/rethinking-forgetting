"""Freeze and submit the 12-run read-only local loss-slice audit."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from recoverable_forgetting.loss_landscape_grid import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare
from recoverable_forgetting.persistence_diagnostic import atomic_json, digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    manifest = prepare(args.source, args.output)
    print(manifest, flush=True)
    if not args.submit:
        return
    array = ["sbatch", "--parsable", "--array=0-11%2",
             f"--export=ALL,MANIFEST={manifest}",
             "scripts/_loss_landscape_grid_job.sh"]
    job_id = subprocess.check_output(array, text=True).strip().split(";")[0]
    summary = ["sbatch", "--parsable", f"--dependency=afterany:{job_id}",
               f"--export=ALL,MANIFEST={manifest}",
               "scripts/_loss_landscape_grid_summary_job.sh"]
    summary_id = subprocess.check_output(summary, text=True).strip().split(";")[0]
    atomic_json(manifest.parent / "submission.json", {
        "manifest_sha256": digest(manifest), "job_id": job_id,
        "summary_job_id": summary_id, "partition": "lab-chandar",
        "array_command": array, "summary_command": summary,
    })
    print(f"Submitted array {job_id}; summary job {summary_id}", flush=True)


if __name__ == "__main__":
    main()
