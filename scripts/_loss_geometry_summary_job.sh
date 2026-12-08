#!/bin/bash
# Aggregate local loss-geometry results after the array completes.
#SBATCH --job-name=rf-loss-geometry-summary
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/loss-geometry-summary-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/loss-geometry-summary-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --partition=long-cpu
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m recoverable_forgetting.loss_geometry --manifest "${MANIFEST:?}" --summarize
