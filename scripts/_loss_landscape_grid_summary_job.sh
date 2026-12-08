#!/bin/bash
# Aggregate the completed sampled loss slices.
#SBATCH --job-name=rf-loss-slice-summary
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/loss-slice-summary-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/loss-slice-summary-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --partition=lab-chandar
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m recoverable_forgetting.loss_landscape_grid --manifest "${MANIFEST:?}" --summarize
