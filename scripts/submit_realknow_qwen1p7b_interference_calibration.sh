#!/bin/bash
# Calibrate two stronger DBpedia interference intensities on the same Qwen seed.
set -euo pipefail
ROOT=/network/scratch/i/istabrak.abbes/rethink_forgetting
CONFIG="$ROOT/configs/realknow_qwen1p7b_interference_calibration.yaml"
JOB="$ROOT/scripts/_realknow_interaction_job.sh"
mkdir -p "$ROOT/logs"

for steps in 800 1200; do
  out="$ROOT/results/recoverable_forgetting/realknow_qwen1p7b_calibration_b${steps}"
  extra="n_train_steps=${steps} output_dir=${out}"
  sbatch --job-name="rf-qcal-${steps}" \
    --export="ALL,CONFIG=${CONFIG},SEED=42,EXTRA=${extra}" "$JOB"
done
