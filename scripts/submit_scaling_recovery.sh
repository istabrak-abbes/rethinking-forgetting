#!/bin/bash
# Forgetting scaling law with the RIGOROUS metric (recovery suite, eviction floor
# surviving N->1e6), open-generation, heavy LoRA, on the Qwen3 ladder.
# 3 seeds at the existing scales (0.6/1.7/4B) to test the counterintuitive
# non-monotonic result; single seed at the new large scales (8/14B).
# Idempotent. Usage: bash scripts/submit_scaling_recovery.sh
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"; mkdir -p logs

CFG=configs/cls_dbpedia_qwen3.yaml
OUT=results/recoverable_forgetting/extk; TASK=dbpedia
REC="lora_r=64 lora_alpha=128 lr=3.0e-4 open_generation=True eval_samples_per_probe=16 \
recovery_suite=True recovery_n_samples=128 recovery_temps=[1.0,1.5,2.0] \
decode_budgets=[1,10,100,1000,10000,150000] output_dir=$OUT"
GK="method_kwargs={'group_size':8,'rl_max_new_tokens':32}"

# model:partition:mem
declare -A NODE=( [Qwen/Qwen3-0.6B]=long:48G [Qwen/Qwen3-1.7B]=long:48G
                  [Qwen/Qwen3-4B]=long:64G [Qwen/Qwen3-8B]=long:80G [Qwen/Qwen3-14B]=long:96G )

submit(){ # model method seed steps_extra
  local M=$1 ME=$2 S=$3 EX=$4
  local SLUG=$(basename "$M"|tr A-Z a-z); local P=${NODE[$M]%%:*}; local MEM=${NODE[$M]##*:}
  local OUTF="$OUT/$SLUG/${TASK}_${ME}_seed${S}.json"
  if [[ -f "$OUTF" ]]; then echo "SKIP $ME $SLUG s$S"; return; fi
  # need gpu type: a100l for 8/14B (80GB), a100 otherwise
  local GRES=gpu:a100:1; case "$M" in *8B|*14B) GRES=gpu:a100l:1;; esac
  local J=$(CONFIG=$CFG MODEL=$M METHOD=$ME SEED=$S EXTRA="$REC $EX" \
     sbatch --parsable --job-name="scl-$ME-$SLUG-s$S" --partition=$P --gres=$GRES \
            --mem=$MEM --time=12:00:00 scripts/submit_recoverable.sh)
  echo "SUBMIT $ME $SLUG s$S -> $J ($GRES,$MEM)"
}

# SFT: 3 seeds at 0.6/1.7/4B; 1 seed at 8/14B
for M in Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B; do
  for S in 42 1 2; do submit "$M" sft $S "n_train_steps=600"; done
done
submit Qwen/Qwen3-8B  sft 42 "n_train_steps=600"
submit Qwen/Qwen3-14B sft 42 "n_train_steps=600"
# GRPO: confirm ~0 floor at large scale (1 seed each); 4B already done
submit Qwen/Qwen3-8B  grpo 42 "n_train_steps=250 $GK"
submit Qwen/Qwen3-14B grpo 42 "n_train_steps=250 $GK"
echo "Scaling-recovery ladder submitted."
