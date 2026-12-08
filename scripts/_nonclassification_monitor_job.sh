#!/bin/bash
#SBATCH --job-name=rf-summary-monitor
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/nonclassification-monitor-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/nonclassification-monitor-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=72:05:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m scripts.monitor_nonclassification --manifest "${MANIFEST:?}"
