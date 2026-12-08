#!/bin/bash
# Launch the real GSM8K continual-learning forgetting comparison (SFT vs
# SFT+smoothing vs GRPO vs GRPO+KL) for one seed. Idempotent: skips cells whose
# result JSON already exists. Each method gets the right steps/rollout kwargs.
#
# Usage: bash scripts/submit_real_gsm8k.sh [SEED] [PARTITION]

set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$RF_ROOT"
mkdir -p logs

CONFIG=configs/gsm8k_cl_qwen3.yaml
SEED=${1:-42}
PARTITION=${2:-long}
MODEL=Qwen/Qwen3-1.7B
TASK=gsm8k
OUTDIR=results/recoverable_forgetting
SLUG_MODEL=qwen3-1.7b

# method -> extra "--set" overrides
declare -A EXTRA_FOR
EXTRA_FOR[sft]="n_train_steps=500"
EXTRA_FOR[sft_smooth]="n_train_steps=500 method_kwargs={'label_smoothing':0.1}"
EXTRA_FOR[grpo]="n_train_steps=150 method_kwargs={'group_size':8,'rl_max_new_tokens':256}"
EXTRA_FOR[grpo_kl]="n_train_steps=150 method_kwargs={'group_size':8,'rl_max_new_tokens':256,'kl_coef':0.05}"

submitted=0; skipped=0
for METHOD in sft sft_smooth grpo grpo_kl; do
  OUT="${OUTDIR}/${SLUG_MODEL}/${TASK}_${METHOD}_seed${SEED}.json"
  if [[ -f "$OUT" && "${FORCE:-0}" != "1" ]]; then
    echo "SKIP   $METHOD seed=$SEED ($OUT)"; ((skipped++)) || true; continue
  fi
  JID=$(CONFIG="$CONFIG" MODEL="$MODEL" TASK="$TASK" METHOD="$METHOD" SEED="$SEED" \
        EXTRA="${EXTRA_FOR[$METHOD]}" FORCE="${FORCE:-0}" \
        sbatch --parsable \
               --job-name="rf-${METHOD}-s${SEED}" \
               --partition="$PARTITION" \
               --gres=gpu:a100:1 --mem=48G --time=06:00:00 \
               scripts/submit_recoverable.sh)
  echo "SUBMIT $METHOD seed=$SEED -> job $JID  (partition=$PARTITION)"
  ((submitted++)) || true
done
echo ""
echo "Real GSM8K grid: $submitted submitted, $skipped skipped."
echo "Watch: squeue -u \$USER ; tail -f logs/recov-<jobid>.out"
