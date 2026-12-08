#!/bin/bash
#SBATCH --job-name=rf-review-pilot
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/review-pilot-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/review-pilot-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m recoverable_forgetting.review_pilot --kind "${KIND:?}"
