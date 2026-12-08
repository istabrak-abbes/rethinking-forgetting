#!/bin/bash
#SBATCH --job-name=rf-summary-analysis
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/nonclassification-summary-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/nonclassification-summary-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m recoverable_forgetting.nonclassification_confirmation --manifest "${MANIFEST:?}" --summarize
