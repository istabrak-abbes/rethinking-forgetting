#!/bin/bash
#SBATCH --job-name=rf-replay-summary
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/replay-forensics-summary-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/replay-forensics-summary-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --partition=long
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m recoverable_forgetting.replay_forensics --manifest "${MANIFEST:?}" --summarize
