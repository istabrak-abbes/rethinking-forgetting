#!/bin/bash
#SBATCH --job-name=rf-rebuttal
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/rebuttal-%x-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/rebuttal-%x-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m recoverable_forgetting.rebuttal_exps ${ARGS:?}
