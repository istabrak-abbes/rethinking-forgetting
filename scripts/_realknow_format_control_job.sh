#!/bin/bash
# Format-collapse controls (prompt ops / adapter shrinkage / content-free restudy).
# Required: CONFIG. Optional: SEED, FORCE, EXTRA.
#SBATCH --job-name=rf-rk-fmt
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/realknow-format-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/realknow-format-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
mkdir -p logs
CONFIG=${CONFIG:?}
OV=()
[[ -n "${SEED:-}" ]] && OV+=("seed=${SEED}")
[[ -n "${EXTRA:-}" ]] && OV+=(${EXTRA})
FF=""
[[ "${FORCE:-0}" == "1" ]] && FF="--force"
"$RF_PYTHON" -m recoverable_forgetting.cli realknow-format-control \
  --config "$CONFIG" ${OV[@]:+--set "${OV[@]}"} $FF
