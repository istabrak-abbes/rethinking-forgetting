#!/bin/bash
# Submit the seven seeds paired with the randomized acquisition factorial.
set -euo pipefail
ROOT=/network/scratch/i/istabrak.abbes/rethink_forgetting
CONFIG="$ROOT/configs/realknow_llama3b_interaction.yaml"
JOB="$ROOT/scripts/_realknow_transfer_job.sh"
mkdir -p "$ROOT/logs"
for seed in 42 43 44 46 47 48 49; do
  sbatch --export=ALL,CONFIG="$CONFIG",SEED="$seed" "$JOB"
done
