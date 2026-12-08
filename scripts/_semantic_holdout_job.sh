#!/bin/bash
# One semantic-holdout run. Required: CONFIG. Optional: SEED, FORCE.
# In an array, task IDs 0..6 map to the paper's seven prespecified seeds.
#SBATCH --job-name=rf-sem-hold
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/semantic-holdout-%A_%a.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/semantic-holdout-%A_%a.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
mkdir -p logs
CONFIG=${CONFIG:?}
if [[ -z "${SEED:-}" ]]; then
  SEEDS=(1 2 3 4 5 42 43)
  SEED=${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}
fi
OV=("seed=${SEED}")
[[ -n "${EXTRA:-}" ]] && OV+=(${EXTRA})
FF=""
[[ "${FORCE:-0}" == "1" ]] && FF="--force"
"$RF_PYTHON" -m recoverable_forgetting.cli semantic-holdout \
  --config "$CONFIG" --set "${OV[@]}" $FF
