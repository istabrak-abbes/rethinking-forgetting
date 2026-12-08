#!/bin/bash
# Launch the full TRACE redo ladder, in disciplined WAVES.
#
# Two mappings (user asked for BOTH):
#   A) TRACE task -> general abilities. Each TRACE task is the *new task*; we
#      measure forgetting of held-out general abilities (mmlu/arc/winogrande)
#      with the sampling+prompt recovery suite. Reuses the standard `run` pipeline.
#   B) TRACE-native sequential. The full TRACE-8 sequence trained on one adapter;
#      R-matrix + avg forgetting + per-task recovery decomposition on the final model.
#
# FULL LADDER: Qwen3 {0.6,1.7,4,8,14}B + Qwen2.5-3B {base,instruct} x {sft,grpo} x 3 seeds.
#
# Usage:  scripts/launch_trace_ladder.sh <wave>
#   wave=B1   Mapping B, sft, seed 42, all 7 models            (validation wave)
#   wave=B    Mapping B, {sft,grpo} x {42,43,44} x 7 models    (full, 42 jobs)
#   wave=A1   Mapping A, sft, seed 42, all 7 models x first TRACE task
#   wave=A    Mapping A, {sft,grpo} x {42,43,44} x 7 models x all TRACE tasks
set -euo pipefail
cd /network/scratch/i/istabrak.abbes/rethink_forgetting
source scripts/env.sh
WAVE=${1:?usage: launch_trace_ladder.sh <B1|B|A1|A>}

# model -> partition/gres/mem (>=4B needs a100l 80G; few-shot x N samples is memory heavy)
SMALL="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen2.5-3B Qwen/Qwen2.5-3B-Instruct"
BIG="Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B"

res_for () {  # echo "gres mem partition time"
  # gres mem partition walltime gen_batch_size
  # gen_batch_size: bound the recovery KV-cache transient while keeping recovery
  # fast. Bigger cards / smaller models tolerate larger batches; 14B stays modest
  # so 24 long few-shot prompts x KV don't OOM the 80G card.
  case "$1" in
    Qwen/Qwen3-0.6B|Qwen/Qwen3-1.7B) echo "gpu:a100:1 48G long 16:00:00 16";;
    Qwen/Qwen2.5-3B|Qwen/Qwen2.5-3B-Instruct) echo "gpu:a100:1 48G long 18:00:00 16";;
    Qwen/Qwen3-4B|Qwen/Qwen3-8B) echo "gpu:a100l:1 80G long 20:00:00 16";;
    Qwen/Qwen3-14B) echo "gpu:a100l:1 80G long 23:00:00 10";;
  esac
}

# recovery science params unchanged (n_samples/temps/probes) so recovery already
# saved at bs=6 stays valid on resume; only batching + walls change.
REC="recovery_on_forgotten=True recovery_n_samples=32 recovery_temps=[1.0,1.5,2.0] recovery_n_shot=3"
TRACE8="trace_cstance,trace_fomc,trace_meetingbank,trace_py150,trace_scienceqa,trace_numglue_cm,trace_numglue_ds,trace_20minuten"

submit_B () {  # model method seed
  local model=$1 method=$2 seed=$3
  read -r gres mem part tlim gbs <<<"$(res_for "$model")"
  local tag="tracelad-B-$(basename "$model")-$method-s$seed"
  CONFIG=configs/continual_trace.yaml SEQUENCE="$TRACE8" METHOD=$method SEED=$seed \
    EXTRA="model_name=$model $REC gen_batch_size=$gbs" \
    sbatch --parsable --job-name="$tag" --partition="$part" --gres="$gres" \
      --mem="$mem" --cpus-per-task=4 --time="$tlim" scripts/_continual_job.sh
}

case "$WAVE" in
  B1)
    for m in $SMALL $BIG; do echo "$m -> $(submit_B "$m" sft 42)"; done ;;
  B)
    for method in sft grpo; do for seed in 42 43 44; do for m in $SMALL $BIG; do
      echo "$method s$seed $m -> $(submit_B "$m" "$method" "$seed")"; done; done; done ;;
  Brest)
    # complement of B1 (sft/seed42): safe to run fully in parallel with B1 --
    # no shared checkpoint dir (slug differs by method/seed).
    for method in sft grpo; do for seed in 42 43 44; do
      [[ "$method" == "sft" && "$seed" == "42" ]] && continue   # owned by B1
      for m in $SMALL $BIG; do
        echo "$method s$seed $m -> $(submit_B "$m" "$method" "$seed")"; done
    done; done ;;
  Recond)
    # Conditioned eviction (recovery on the correct-at-j subset) for every cell.
    # Eval-only: loads after_task_j / after_task_7 checkpoints. Canary-gated:
    # everything depends afterok on the 0.6b sft s42 canary. Cells whose final
    # checkpoint is still training also depend on that training job (2nd arg:
    # "8Bs42:JOBID,14Bs42:JOBID" optional).
    submit_R () {  # model method seed extra_dep
      local model=$1 method=$2 seed=$3 dep=$4
      read -r gres mem part tlim gbs <<<"$(res_for "$model")"
      local d=""; [[ -n "$dep" ]] && d="--dependency=afterok:$dep"
      CONFIG=configs/continual_trace.yaml SEQUENCE="$TRACE8" METHOD=$method SEED=$seed \
        EXTRA="model_name=$model $REC gen_batch_size=$gbs" \
        sbatch --parsable --job-name="recond-$(basename "$model")-$method-s$seed" \
          --partition="$part" --gres="$gres" --mem="$mem" --cpus-per-task=4 \
          --time="$tlim" $d scripts/_recondition_job.sh
    }
    CANARY=$(submit_R Qwen/Qwen3-0.6B sft 42 "")
    echo "canary Qwen3-0.6B sft s42 -> $CANARY"
    DEP_8B_S42=${2:-}; DEP_14B_S42=${3:-}
    for method in sft grpo; do for seed in 42 43 44; do for m in $SMALL $BIG; do
      [[ "$method" == "sft" && "$seed" == "42" && "$m" == "Qwen/Qwen3-0.6B" ]] && continue
      dep="$CANARY"
      [[ "$method" == "grpo" && "$seed" == "42" && "$m" == "Qwen/Qwen3-8B" && -n "$DEP_8B_S42" ]] && dep="$CANARY:$DEP_8B_S42"
      [[ "$method" == "grpo" && "$seed" == "42" && "$m" == "Qwen/Qwen3-14B" && -n "$DEP_14B_S42" ]] && dep="$CANARY:$DEP_14B_S42"
      echo "$method s$seed $m -> $(submit_R "$m" "$method" "$seed" "$dep")"
    done; done; done ;;
  Bgrpobig)
    # big-model GRPO only (4/8/14B x 3 seeds): resubmit after the long-context
    # GRPO-training OOM fix (rl_max_prompt_tokens cap + memory-efficient logprob).
    for seed in 42 43 44; do for m in $BIG; do
      echo "grpo s$seed $m -> $(submit_B "$m" grpo "$seed")"; done; done ;;
  *) echo "wave $WAVE not wired yet (A pending B validation)"; exit 1 ;;
esac
echo "submitted wave $WAVE"