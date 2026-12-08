#!/bin/bash
# Controlled syntax-distance / LoRA-gradient-alignment sweep. Required: CONFIG.
# Optional: SEED, FORCE.
#SBATCH --job-name=rf-rk-syntax
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/realknow-syntax-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/realknow-syntax-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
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
"$RF_PYTHON" -m recoverable_forgetting.cli realknow-syntax \
  --config "$CONFIG" ${OV[@]:+--set "${OV[@]}"} $FF
