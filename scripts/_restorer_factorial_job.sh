#!/bin/bash
#SBATCH --job-name=rf-restorer-factorial
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/restorer-factorial-%A_%a.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/restorer-factorial-%A_%a.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -u -m recoverable_forgetting.restorer_factorial --manifest "${MANIFEST:?}" --index "${SLURM_ARRAY_TASK_ID:?}"
