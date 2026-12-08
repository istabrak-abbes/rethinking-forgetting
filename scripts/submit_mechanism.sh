#!/bin/bash
# Controlled NTK mechanism experiment (proposal Section 7). CPU-only, seconds
# per seed -- run many seeds for variance bars on Figure 3.
#
# Usage: bash scripts/submit_mechanism.sh        # submits SEEDS as one array-ish loop
#        bash scripts/submit_mechanism.sh local   # run inline on this node
#SBATCH --job-name=recov-mech
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/mech-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/mech-%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --partition=long

set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
mkdir -p logs results/mechanism

SEEDS=(0 1 2 3 4)

if [[ "${1:-}" == "local" || -n "${SLURM_JOB_ID:-}" ]]; then
  for SEED in "${SEEDS[@]}"; do
    "$RF_PYTHON" -m recoverable_forgetting.cli mechanism \
        --seed "$SEED" --out "results/mechanism/seed${SEED}.json"
  done
else
  sbatch "$0"
fi
