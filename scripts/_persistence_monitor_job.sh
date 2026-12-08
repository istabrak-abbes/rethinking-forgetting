#!/bin/bash
#SBATCH --job-name=rf-persist-monitor
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/persistence-monitor-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/persistence-monitor-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=24:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m scripts.monitor_persistence_diagnostic --manifest "${MANIFEST:?}" --job-id "${EXPERIMENT_JOB:?}" --watch
