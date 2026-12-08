#!/bin/bash
# Predict-forgetting experiment: forecast per-probe forgetting from the base-model
# NTK (no training), then fine-tune and measure how well it held. SFT vs GRPO.
# Usage: bash scripts/submit_predict.sh [SEED] [PARTITION]
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"; mkdir -p logs

SEED=${1:-42}; PARTITION=${2:-long}
CONFIG=${3:-${CONFIG:-configs/gsm8k_cl_qwen3.yaml}}
rd() { "$RF_PYTHON" -c "import yaml;print((yaml.safe_load(open('$CONFIG'))or{}).get('$1',''))"; }
OUTDIR=results/recoverable_forgetting
SLUG_MODEL=$(basename "$(rd model_name)" | tr '[:upper:]' '[:lower:]'); TASK=$(rd task)

declare -A EXTRA_FOR
EXTRA_FOR[sft]="n_train_steps=300 lr=1.0e-4"
EXTRA_FOR[grpo]="n_train_steps=150 lr=1.0e-4 method_kwargs={'group_size':8,'rl_max_new_tokens':256}"

submitted=0; skipped=0
for METHOD in sft grpo; do
  OUT="${OUTDIR}/predict/${SLUG_MODEL}/${TASK}_${METHOD}_seed${SEED}.json"
  if [[ -f "$OUT" && "${FORCE:-0}" != "1" ]]; then
    echo "SKIP $METHOD ($OUT)"; ((skipped++)) || true; continue; fi
  JID=$(CONFIG="$CONFIG" METHOD="$METHOD" SEED="$SEED" \
        EXTRA="${EXTRA_FOR[$METHOD]} ${EXTRA:-}" FORCE="${FORCE:-0}" \
        sbatch --parsable --job-name="rfp-${METHOD}-s${SEED}" \
               --partition="$PARTITION" \
               scripts/_predict_job.sh)
  echo "SUBMIT predict $METHOD seed=$SEED -> job $JID"
  ((submitted++)) || true
done
echo ""; echo "Predict grid: $submitted submitted, $skipped skipped."
