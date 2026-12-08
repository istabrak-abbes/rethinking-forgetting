#!/bin/bash
# Bounded monitor; never retries or edits results.
#SBATCH --job-name=rf-scale-monitor
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/scale-monitor-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/scale-monitor-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=24:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
OUT=results/recoverable_forgetting/extk/qwen3-4b/dbpedia_sft_seed1.json
for i in $(seq 1 1440); do
  state=$(sacct -j "${TARGET_JOB:?}" --format=State -n -P | head -1 | tr -d ' ' || true)
  if [[ -f "$OUT" ]]; then echo "$(date -Is) artifact complete"; exit 0; fi
  echo "$(date -Is) job=$state artifact=missing"
  case "$state" in FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*) exit 2;; esac
  sleep 60
done
exit 3
