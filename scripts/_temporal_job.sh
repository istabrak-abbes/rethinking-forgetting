#!/bin/bash
# Train one cell with step snapshots, then run the temporal-sampling operator.
# Required: CONFIG. Optional: METHOD, MODEL, SEED, EXTRA, FORCE.
#SBATCH --job-name=rf-temporal
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/tmprl-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/tmprl-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=20:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"; mkdir -p logs
CONFIG=${CONFIG:?}
OV=(); [[ -n "${METHOD:-}" ]] && OV+=("method=${METHOD}")
[[ -n "${MODEL:-}" ]] && OV+=("model_name=${MODEL}")
[[ -n "${SEED:-}" ]] && OV+=("seed=${SEED}")
[[ -n "${EXTRA:-}" ]] && OV+=(${EXTRA})
FF=""; [[ "${FORCE:-0}" == "1" ]] && FF="--force"
"$RF_PYTHON" -m recoverable_forgetting.cli run --config "$CONFIG" ${OV[@]:+--set "${OV[@]}"} $FF
"$RF_PYTHON" -m recoverable_forgetting.cli temporal --config "$CONFIG" ${OV[@]:+--set "${OV[@]}"} $FF
