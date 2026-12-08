#!/bin/bash
# Idempotent grid launcher: fans the (method x seed) grid out across SLURM jobs
# for a given config/model/task. Skips cells whose result JSON already exists.
#
# Usage:
#   bash scripts/submit_grid.sh [CONFIG] [MODEL] [TASK]
# Defaults: configs/mvp.yaml, the model/task in that config.
#
# Edit METHODS / SEEDS below to widen the grid (scaling ladder, proposal S9).

set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$RF_ROOT"
mkdir -p logs

CONFIG=${1:-configs/mvp.yaml}
MODEL=${2:-}
TASK=${3:-}

METHODS=(sft sft_smooth grpo grpo_kl replay)
SEEDS=(42 1 2)

# read defaults (model/task/output_dir) out of the yaml for the skip check
read_yaml() { "$RF_PYTHON" -c "import yaml,sys;print((yaml.safe_load(open('$CONFIG')) or {}).get('$1',''))"; }
MODEL=${MODEL:-$(read_yaml model_name)}
TASK=${TASK:-$(read_yaml task)}
OUTDIR=$(read_yaml output_dir); OUTDIR=${OUTDIR:-results/recoverable_forgetting}
SLUG_MODEL=$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')

submitted=0; skipped=0
for METHOD in "${METHODS[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    OUT="${OUTDIR}/${SLUG_MODEL}/${TASK}_${METHOD}_seed${SEED}.json"
    if [[ -f "$OUT" && "${FORCE:-0}" != "1" ]]; then
      echo "SKIP   $METHOD seed=$SEED ($OUT)"; ((skipped++)) || true; continue
    fi
    JID=$(CONFIG="$CONFIG" MODEL="$MODEL" TASK="$TASK" METHOD="$METHOD" SEED="$SEED" \
          FORCE="${FORCE:-0}" \
          sbatch --job-name="rf-${METHOD}-s${SEED}" \
                 --parsable scripts/submit_recoverable.sh)
    echo "SUBMIT $METHOD seed=$SEED -> job $JID"
    ((submitted++)) || true
  done
done
echo ""
echo "Grid: $submitted submitted, $skipped skipped  (config=$CONFIG model=$MODEL task=$TASK)"
