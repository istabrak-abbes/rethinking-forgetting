#!/bin/bash
# Runs after both calibration jobs succeed; submits one gated seven-seed grid.
#SBATCH --job-name=rf-qcal-select
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/realknow-qcal-select-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/realknow-qcal-select-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"

MODEL=qwen3-1.7b
P800="$RF_ROOT/results/recoverable_forgetting/realknow_qwen1p7b_calibration_b800/realknow_interaction/${MODEL}__realknow_interaction_seed42.json"
P1200="$RF_ROOT/results/recoverable_forgetting/realknow_qwen1p7b_calibration_b1200/realknow_interaction/${MODEL}__realknow_interaction_seed42.json"
SELECTION="$RF_ROOT/results/recoverable_forgetting/realknow_qwen1p7b_strong_selection.json"

steps=$("$RF_PYTHON" -m recoverable_forgetting.analysis.select_qwen_interference \
  "$P800" "$P1200" --out "$SELECTION")
CONFIG="$RF_ROOT/configs/realknow_qwen1p7b_interaction.yaml"
JOB="$RF_ROOT/scripts/_realknow_interaction_job.sh"
out="$RF_ROOT/results/recoverable_forgetting/realknow_qwen1p7b_interaction_strong_b${steps}"

echo "Selected ${steps} interference microbatches; submitting seven-seed factorial."
for seed in 42 43 44 46 47 48 49; do
  extra="n_train_steps=${steps} output_dir=${out}"
  sbatch --job-name="rf-qstrong-${steps}-s${seed}" \
    --export="ALL,CONFIG=${CONFIG},SEED=${seed},EXTRA=${extra}" "$JOB"
done
