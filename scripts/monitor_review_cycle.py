"""Read-only monitoring of this review cycle; never interprets partial outcomes.

Use --watch for a durable terminal session. Output records progress and Slurm
states, not restoration scores; failed jobs require diagnosis, not blind retries.
"""
import argparse
import datetime
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/recoverable_forgetting"
MANIFESTS = (RESULTS / "review_20260907/manifest.json",
             RESULTS / "review_20260908_pairs/manifest.json",
             RESULTS / "review_20260908_gsm8k_confirmation/audit_manifest.json")
JOBS = ("10702516", "10702517", "10702518", "10704300", "10704617", "10704957", "10705201")


def progress(manifest_path, results_root=RESULTS):
    entries = json.loads(manifest_path.read_text())
    # File presence is not scheduler state: a confirmation can be training
    # long before its first audit cell is written, or a failed job can leave
    # a partial file. Keep those observations separate from the live queue.
    summary = {"expected": len(entries), "complete": 0, "no_audit_file": 0,
               "partial_audits": [], "unreadable": []}
    for entry in entries:
        path = Path(entry["output"])
        if not path.exists():
            summary["no_audit_file"] += 1
            continue
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            summary["unreadable"].append({"path": str(path), "error": str(exc)})
            continue
        if data.get("status") == "complete":
            summary["complete"] += 1
        else:
            summary["partial_audits"].append({"path": str(path.relative_to(results_root)),
                                              "cells": len(data.get("cells", []))})
    return summary


def snapshot():
    try:
        queue = subprocess.run(["squeue", "--noheader", "--jobs", ",".join(JOBS),
            "--format=%i|%T|%M|%R"], capture_output=True, text=True, check=False,
            timeout=20)
        queue_lines = queue.stdout.strip().splitlines()
        queue_error = queue.stderr.strip()
        if queue.returncode and not queue_error:
            queue_error = f"squeue exited {queue.returncode}"
    except (subprocess.TimeoutExpired, OSError) as exc:
        queue_lines, queue_error = [], str(exc)
    return {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "queue": queue_lines, "queue_error": queue_error,
            "audits": {p.parent.name: progress(p) for p in MANIFESTS},
            "pilots": {kind: [str(p.relative_to(RESULTS)) for p in
                (RESULTS / f"review_20260907_{kind}").glob("realknow_interaction/*.json")]
                for kind in ("full1b", "gsm8k")},
            "calibration_decisions": [str(p.relative_to(RESULTS)) for p in
                (RESULTS / "review_20260908_gsm8k_calibration").glob("b*/decision.json")]}


def keep_watching(status):
    # A failed observation is not evidence that the jobs ended. The monitor
    # retries only the read-only query; it never resubmits an experiment.
    return bool(status["queue"] or status["queue_error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    if args.interval < 30:
        parser.error("use at least 30 seconds between scheduler queries")
    while True:
        status = snapshot()
        print(json.dumps(status), flush=True)
        if not args.watch or not keep_watching(status):
            break
        time.sleep(args.interval)
