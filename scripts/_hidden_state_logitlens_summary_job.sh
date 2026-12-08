#!/bin/bash
# Aggregate the logit-lens diagnostic after all task results are available.
#SBATCH --job-name=rf-logitlens-summary
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/logitlens-summary-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/logitlens-summary-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m recoverable_forgetting.hidden_state_logitlens \
  --manifest "${MANIFEST:?}" --summarize
