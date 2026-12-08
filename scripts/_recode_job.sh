#!/bin/bash
# One interface-recoding cell. Required: CONFIG, TASK. Optional: SEED, EXTRA, FORCE.
#SBATCH --job-name=rf-recode
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/recode-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/recode-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"; mkdir -p logs
CONFIG=${CONFIG:?}; OV=("task=${TASK:?}")
[[ -n "${SEED:-}" ]] && OV+=("seed=${SEED}")
[[ -n "${EXTRA:-}" ]] && OV+=(${EXTRA})
FF=""; [[ "${FORCE:-0}" == "1" ]] && FF="--force"
"$RF_PYTHON" -m recoverable_forgetting.cli recode --config "$CONFIG" --set "${OV[@]}" $FF
