"""Freeze and submit a bounded logit-lens audit of saved checkpoints."""
import argparse
import json
import subprocess
from pathlib import Path

from recoverable_forgetting.hidden_state_logitlens import prepare
from recoverable_forgetting.persistence_diagnostic import atomic_json, digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    from recoverable_forgetting.hidden_state_logitlens import DEFAULT_OUTPUT, DEFAULT_SOURCE
    manifest = prepare(args.source or DEFAULT_SOURCE, args.output or DEFAULT_OUTPUT)
    print(manifest, flush=True)
    if args.submit:
        sha = digest(manifest)
        cmd = ["sbatch", "--parsable", "--array=0-11%2",
               f"--export=ALL,MANIFEST={manifest}",
               "scripts/_hidden_state_logitlens_job.sh"]
        job_id = subprocess.check_output(cmd, text=True).strip().split(";")[0]
        summary_cmd = ["sbatch", "--parsable", f"--dependency=afterany:{job_id}",
                       f"--export=ALL,MANIFEST={manifest}",
                       "scripts/_hidden_state_logitlens_summary_job.sh"]
        summary_job_id = subprocess.check_output(summary_cmd, text=True).strip().split(";")[0]
        receipt = manifest.parent / "submission.json"
        atomic_json(receipt, {"manifest_sha256": sha, "job_id": job_id,
                              "summary_job_id": summary_job_id, "command": cmd,
                              "summary_command": summary_cmd})
        print("Submitted array", job_id, "summary", summary_job_id, flush=True)
