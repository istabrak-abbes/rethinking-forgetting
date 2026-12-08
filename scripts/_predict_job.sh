#!/bin/bash
# Predict-forgetting job body (env-var driven, like submit_recoverable.sh).
# Uses the env-var override mechanism so quoted dicts (method_kwargs={...})
# survive intact -- unlike `sbatch --wrap`, which re-parses and strips quotes.
# Required: CONFIG. Optional: METHOD, SEED, EXTRA, FORCE.
#SBATCH --job-name=rf-predict
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/predict-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/predict-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --partition=long

set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"; mkdir -p logs

CONFIG=${CONFIG:?set CONFIG=configs/<name>.yaml}
OVERRIDES=()
[[ -n "${METHOD:-}" ]] && OVERRIDES+=("method=${METHOD}")
[[ -n "${SEED:-}"   ]] && OVERRIDES+=("seed=${SEED}")
[[ -n "${EXTRA:-}"  ]] && OVERRIDES+=(${EXTRA})
FORCE_FLAG=""; [[ "${FORCE:-0}" == "1" ]] && FORCE_FLAG="--force"

echo "Config: $CONFIG | Overrides: ${OVERRIDES[*]:-<none>}"
"$RF_PYTHON" -m recoverable_forgetting.cli predict \
    --config "$CONFIG" ${OVERRIDES[@]:+--set "${OVERRIDES[@]}"} $FORCE_FLAG
