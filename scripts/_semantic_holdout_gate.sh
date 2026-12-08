#!/bin/bash
# Validate seed-42 acquisition/interference, then submit the seven-seed grid.
#SBATCH --job-name=rf-sem-gate
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/semantic-holdout-gate-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/semantic-holdout-gate-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --partition=long-cpu
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"

PILOT_JSON="results/recoverable_forgetting/semantic_holdout_llama3b_pilot/semantic_holdout/llama-3.2-3b__semantic_holdout_seed42.json"
"$RF_PYTHON" - "$PILOT_JSON" <<'PY'
import json
import sys

path = sys.argv[1]
result = json.load(open(path))
post_a = result["post_A"]
post_b = result["post_B"]
checks = {
    "held-out acquisition A >= .75": post_a["A"]["greedy"] >= 0.75,
    "held-out acquisition C >= .75": post_a["C"]["greedy"] >= 0.75,
    "withheld B <= .20": post_a["B"]["greedy"] <= 0.20,
    "post-B acquired mean <= .15": (
        post_b["A"]["greedy"] + post_b["C"]["greedy"]) / 2 <= 0.15,
    "DBpedia accuracy >= .50": result["b_task_acc"] >= 0.50,
    "zero train/eval prompt overlap": (
        result["prompt_audit"]["train_evaluation_exact_overlap"] == 0),
}
for label, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'}  {label}")
if not all(checks.values()):
    raise SystemExit("pilot gate failed; full semantic-holdout grid not submitted")
PY

FULL_JOB=$(sbatch --parsable --array=0-6 \
  --export=ALL,CONFIG=configs/semantic_holdout_llama3b.yaml \
  scripts/_semantic_holdout_job.sh)
echo "semantic-holdout gate passed; submitted full array ${FULL_JOB}"
