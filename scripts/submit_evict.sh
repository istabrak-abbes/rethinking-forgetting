#!/bin/bash
# Aggressive eviction experiment: SFT vs GRPO (matched-ish), open-generation eval,
# heavy LoRA -- to surface the permanent floor. Idempotent.
# Usage: bash scripts/submit_evict.sh [SEED] [PARTITION]

set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"; mkdir -p logs

SEED=${1:-42}
PARTITION=${2:-long}
CONFIG=${3:-configs/gsm8k_evict_qwen3.yaml}
rd() { "$RF_PYTHON" -c "import yaml;print((yaml.safe_load(open('$CONFIG'))or{}).get('$1',''))"; }
MODEL=$(rd model_name); TASK=$(rd task)
OUTDIR=results/recoverable_forgetting
SLUG_MODEL=$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')

declare -A EXTRA_FOR
# heavy SFT to evict; GRPO at the same LoRA capacity but its own (stable) LR/steps
EXTRA_FOR[sft]="name=evict_sft n_train_steps=1200 lr=3.0e-4"
EXTRA_FOR[grpo]="name=evict_grpo n_train_steps=300 lr=1.0e-4 method_kwargs={'group_size':8,'rl_max_new_tokens':256}"

submitted=0; skipped=0
for METHOD in sft grpo; do
  OUT="${OUTDIR}/${SLUG_MODEL}/${TASK}_${METHOD}_seed${SEED}.json"
  # NOTE: name override -> result still keyed by slug (task_method_seed); to keep
  # both the mild and aggressive runs, write the aggressive ones to a subdir.
  OUT="${OUTDIR}/evict/${SLUG_MODEL}/${TASK}_${METHOD}_seed${SEED}.json"
  if [[ -f "$OUT" && "${FORCE:-0}" != "1" ]]; then
    echo "SKIP   $METHOD ($OUT)"; ((skipped++)) || true; continue
  fi
  JID=$(CONFIG="$CONFIG" MODEL="$MODEL" TASK="$TASK" METHOD="$METHOD" SEED="$SEED" \
        EXTRA="${EXTRA_FOR[$METHOD]} output_dir=${OUTDIR}/evict" FORCE="${FORCE:-0}" \
        sbatch --parsable --job-name="rfx-${METHOD}-s${SEED}" \
               --partition="$PARTITION" --gres=gpu:a100:1 --mem=48G --time=10:00:00 \
               scripts/submit_recoverable.sh)
  echo "SUBMIT $METHOD seed=$SEED -> job $JID  (partition=$PARTITION)"
  ((submitted++)) || true
done
echo ""; echo "Eviction grid: $submitted submitted, $skipped skipped."
