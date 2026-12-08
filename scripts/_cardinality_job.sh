#!/bin/bash
# Sequential continual-learning job (env-var driven). Required: CONFIG, SEQUENCE.
# Optional: METHOD, SEED, EXTRA, FORCE.
#SBATCH --job-name=rf-cardinality
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/card-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/card-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=14:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"; mkdir -p logs
CONFIG=${CONFIG:?}; SEQUENCE=${SEQUENCE:?}
OV=(); [[ -n "${METHOD:-}" ]] && OV+=("method=${METHOD}")
[[ -n "${SEED:-}" ]] && OV+=("seed=${SEED}"); [[ -n "${EXTRA:-}" ]] && OV+=(${EXTRA})
FF=""; [[ "${FORCE:-0}" == "1" ]] && FF="--force"
"$RF_PYTHON" -m recoverable_forgetting.cli cardinality --config "$CONFIG" \
    --sequence "$SEQUENCE" ${OV[@]:+--set "${OV[@]}"} $FF
