#!/bin/bash
#SBATCH --job-name=rf-verifymatch
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/verify_match-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/verify_match-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" scratchpad_verify_match.py
