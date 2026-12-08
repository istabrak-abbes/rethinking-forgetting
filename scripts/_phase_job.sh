#!/bin/bash
# One access/erasure phase-diagram branch. Resource flags are set by launcher.
# Required: CONFIG, BRANCH. Optional: SEED, EXTRA, FORCE.
#SBATCH --job-name=rf-phase
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/phase-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/phase-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
mkdir -p logs

CONFIG=${CONFIG:?CONFIG is required}
BRANCH=${BRANCH:?BRANCH is required}
OV=()
[[ -n "${SEED:-}" ]] && OV+=("seed=${SEED}")
if [[ -n "${EXTRA:-}" ]]; then
  # Values passed here intentionally contain no shell whitespace.
  read -r -a EXTRA_OV <<<"$EXTRA"
  OV+=("${EXTRA_OV[@]}")
fi
FF=()
[[ "${FORCE:-0}" == "1" ]] && FF+=(--force)

"$RF_PYTHON" -m recoverable_forgetting.cli phase-diagram \
  --config "$CONFIG" --branch "$BRANCH" \
  ${OV[@]:+--set "${OV[@]}"} "${FF[@]}"

