#!/bin/bash
# DBpedia accuracy under LoRA-update scaling (eval-only; all 7 factorial seeds).
#SBATCH --job-name=rf-scale-db
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/adapter-scale-dbpedia-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/adapter-scale-dbpedia-%j.err
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m recoverable_forgetting.adapter_scale_dbpedia \
  --config configs/realknow_llama3b_interaction.yaml
