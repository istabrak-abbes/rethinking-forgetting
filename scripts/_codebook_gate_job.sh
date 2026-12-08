#!/bin/bash
# CPU validity gate between the acquisition canary and the full GPU grid.
#SBATCH --job-name=rf-codebook-gate
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/codebook-gate-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/codebook-gate-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --partition=long-cpu
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m recoverable_forgetting.analysis.codebook_gate \
  --canary "${CANARY_RESULT:?}" --min-acquisition "${MIN_ACQUISITION:-0.90}"
