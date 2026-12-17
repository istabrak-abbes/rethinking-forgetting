#!/bin/bash
# One fixed (dose-style) map cell: full factorial, then restorers.  Usage: sbatch ... scripts/_rv3_cell.sh CELL SEED
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
"$RF_PYTHON" -m recoverable_forgetting.resub_map full --cell "$1" --seed "$2"
"$RF_PYTHON" -m recoverable_forgetting.resub_map rest --cell "$1" --seed "$2"
