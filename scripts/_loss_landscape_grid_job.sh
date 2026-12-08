#!/bin/bash
# Read-only sampled 2-D local loss slice on saved post-interference checkpoints.
# Required: MANIFEST, SLURM_ARRAY_TASK_ID.
#SBATCH --job-name=rf-loss-slice
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/loss-slice-%A_%a.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/loss-slice-%A_%a.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --partition=lab-chandar
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
mkdir -p logs
"$RF_PYTHON" -m recoverable_forgetting.loss_landscape_grid \
  --manifest "${MANIFEST:?}" --index "${SLURM_ARRAY_TASK_ID:?}"
