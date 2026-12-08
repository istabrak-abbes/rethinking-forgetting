#!/bin/bash
# Aggregate the discovery matrix. Exit 0 only when the preregistered phase gate passes.
#SBATCH --job-name=rf-phase-gate
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/phase-gate-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/phase-gate-%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --partition=long-cpu
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
mkdir -p results/recoverable_forgetting/phase_olmo/analysis
"$RF_PYTHON" -m recoverable_forgetting.analysis.phase_gate \
  results/recoverable_forgetting/phase_olmo \
  --json-out results/recoverable_forgetting/phase_olmo/analysis/discovery_gate.json

