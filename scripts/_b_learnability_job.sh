#!/bin/bash
# One Phase-B-only learnability cell. Resource flags are set by the launcher.
# Required: CONFIG. Optional: SEED, EXTRA, FORCE.
#SBATCH --job-name=rf-b-learn
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/b-learn-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/b-learn-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
mkdir -p logs

CONFIG=${CONFIG:?CONFIG is required}
OV=()
[[ -n "${SEED:-}" ]] && OV+=("seed=${SEED}")
if [[ -n "${EXTRA:-}" ]]; then
  read -r -a EXTRA_OV <<<"$EXTRA"
  OV+=("${EXTRA_OV[@]}")
fi
FF=()
[[ "${FORCE:-0}" == "1" ]] && FF+=(--force)

"$RF_PYTHON" -m recoverable_forgetting.cli b-learnability \
  --config "$CONFIG" \
  ${OV[@]:+--set "${OV[@]}"} "${FF[@]}"
