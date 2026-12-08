#!/bin/bash
# Submit format-collapse controls for the factorial seeds (canary 42 submitted separately).
set -euo pipefail
ROOT=/network/scratch/i/istabrak.abbes/rethink_forgetting
CONFIG="$ROOT/configs/realknow_llama3b_interaction.yaml"
JOB="$ROOT/scripts/_realknow_format_control_job.sh"
mkdir -p "$ROOT/logs"
for seed in "$@"; do
  sbatch --export=ALL,CONFIG="$CONFIG",SEED="$seed" "$JOB"
done
