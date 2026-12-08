#!/bin/bash
#SBATCH --job-name=rf-summary-interference
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/nonclassification-%A_%a.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/nonclassification-%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --constraint=x86_64&(ampere|lovelace)
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m recoverable_forgetting.nonclassification_confirmation --manifest "${MANIFEST:?}" --index "${SLURM_ARRAY_TASK_ID:?}"
