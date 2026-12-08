#!/bin/bash
# Aggregate the three Phase-B-only learnability cells on long-cpu.
#SBATCH --job-name=rf-b-learn-gate
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/b-learn-gate-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/b-learn-gate-%j.err
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"

"$RF_PYTHON" -m recoverable_forgetting.analysis.b_learnability_gate \
  --root results/recoverable_forgetting/phase_b_pilot/b_learnability \
  --out results/recoverable_forgetting/phase_b_pilot/analysis/gate.json \
  --expected 3

