#!/bin/bash
# Scaling / metric-validation study across the Qwen3 size ladder.
# Reports Forget@k vs (sampling budget k, model scale, temperature).
# SFT across the full ladder (cheap, no rollouts); GRPO at a subset for the
# SFT-vs-RL asymmetry. Idempotent. Usage: bash scripts/submit_scaling.sh [SEED] [PART]
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"; mkdir -p logs

SEED=${1:-42}; PARTITION=${2:-long}
CONFIG=configs/scaling_qwen3.yaml
OUTDIR=results/recoverable_forgetting/scaling; TASK=gsm8k

SFT_MODELS=(Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B)
GRPO_MODELS=(Qwen/Qwen3-1.7B Qwen/Qwen3-4B)

# bigger models need more memory / time
mem_for() { case "$1" in *0.6B|*1.7B) echo 48G;; *4B) echo 64G;; *) echo 80G;; esac; }

submit() {  # $1=model $2=method $3=extra
  local MODEL="$1" METHOD="$2" EXTRA="$3"
  local SLUG=$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')
  local OUT="${OUTDIR}/${SLUG}/${TASK}_${METHOD}_seed${SEED}.json"
  if [[ -f "$OUT" && "${FORCE:-0}" != "1" ]]; then echo "SKIP $METHOD $SLUG"; return; fi
  local JID=$(CONFIG="$CONFIG" MODEL="$MODEL" METHOD="$METHOD" SEED="$SEED" \
        EXTRA="$EXTRA output_dir=$OUTDIR" FORCE="${FORCE:-0}" \
        sbatch --parsable --job-name="rfs-${METHOD}-${SLUG}" \
               --partition="$PARTITION" --gres=gpu:a100:1 --mem="$(mem_for "$MODEL")" \
               --time=10:00:00 scripts/submit_recoverable.sh)
  echo "SUBMIT $METHOD $SLUG -> job $JID"
}

for M in "${SFT_MODELS[@]}"; do
  submit "$M" sft "n_train_steps=800 lr=3.0e-4"
done
for M in "${GRPO_MODELS[@]}"; do
  submit "$M" grpo "n_train_steps=200 lr=1.0e-4 method_kwargs={'group_size':8,'rl_max_new_tokens':256}"
done
echo ""; echo "Scaling ladder submitted (SFT x4 + GRPO x2)."
