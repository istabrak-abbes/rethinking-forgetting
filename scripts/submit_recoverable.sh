#!/bin/bash
# Generic single experiment-grid cell (one model x method x task x seed).
# All parameters come from env vars so one script serves the whole grid.
#
# Required env vars:
#   CONFIG   path to a base yaml (e.g. configs/mvp.yaml)
# Optional env vars:
#   METHOD   sft | sft_smooth | grpo | grpo_kl | replay   (overrides config)
#   MODEL    HF model id                                   (overrides config)
#   TASK     registered new-task key                       (overrides config)
#   SEED     integer                                       (overrides config)
#   EXTRA    extra "key=value key=value" overrides passed to --set
#   FORCE    set to 1 to recompute even if the result JSON exists
#
# Submit via submit_grid.sh -- not directly.
#SBATCH --job-name=recov-forget
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/recov-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/recov-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --partition=long

set -euo pipefail
# Under SLURM $0 is a spooled copy, so source env.sh by absolute path.
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
mkdir -p logs

CONFIG=${CONFIG:?set CONFIG=configs/<name>.yaml}

OVERRIDES=()
[[ -n "${METHOD:-}" ]] && OVERRIDES+=("method=${METHOD}")
[[ -n "${MODEL:-}"  ]] && OVERRIDES+=("model_name=${MODEL}")
[[ -n "${TASK:-}"   ]] && OVERRIDES+=("task=${TASK}")
[[ -n "${SEED:-}"   ]] && OVERRIDES+=("seed=${SEED}")
[[ -n "${EXTRA:-}"  ]] && OVERRIDES+=(${EXTRA})

FORCE_FLAG=""
[[ "${FORCE:-0}" == "1" ]] && FORCE_FLAG="--force"

echo "Config:    $CONFIG"
echo "Overrides: ${OVERRIDES[*]:-<none>}"

"$RF_PYTHON" -m recoverable_forgetting.cli run \
    --config "$CONFIG" \
    ${OVERRIDES[@]:+--set "${OVERRIDES[@]}"} \
    $FORCE_FLAG
