#!/bin/bash
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/resub-%x-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/resub-%x-%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m recoverable_forgetting.resub_map ${ARGS:?}
