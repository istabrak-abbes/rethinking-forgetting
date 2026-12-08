#!/bin/bash
# One codebook-memory branch. Required: CONFIG, BRANCH. Optional: SEED, FORCE.
#SBATCH --job-name=rf-codebook
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/codebook-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/codebook-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"; mkdir -p logs
CONFIG=${CONFIG:?}; BRANCH=${BRANCH:?}
OV=(); [[ -n "${SEED:-}" ]] && OV+=("seed=${SEED}")
[[ -n "${EXTRA:-}" ]] && OV+=(${EXTRA})
FF=""; [[ "${FORCE:-0}" == "1" ]] && FF="--force"
"$RF_PYTHON" -m recoverable_forgetting.cli codebook-memory \
  --config "$CONFIG" --branch "$BRANCH" ${OV[@]:+--set "${OV[@]}"} $FF

