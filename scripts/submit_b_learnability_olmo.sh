#!/bin/bash
# Submit the minimal OLMo Phase-B-only learnability pilot.
#
# Cells:
#   LoRA r16  @ 3e-4
#   LoRA r256 @ 1e-4
#   full AdamW @ 3e-5
#
# GPU work runs on long. Model prefetch and the final gate run on long-cpu.
set -euo pipefail
cd /network/scratch/i/istabrak.abbes/rethink_forgetting
source scripts/env.sh

CONFIG=configs/b_learnability_olmo.yaml
REVISION=step549000-tokens2303B

PREFETCH=$(REVISIONS="$REVISION" sbatch --parsable \
  --partition=long-cpu --cpus-per-task=2 --mem=16G --time=12:00:00 \
  scripts/_prefetch_olmo_job.sh)
echo "prefetch -> $PREFETCH"

JOBS=()

submit_cell () {
  local tag=$1 mode=$2 rank=$3 alpha=$4 lr=$5 gres=$6 mem=$7 gc=$8
  local id
  id=$(CONFIG="$CONFIG" SEED=42 \
    EXTRA="model_revision=$REVISION finetune_mode=$mode lora_r=$rank lora_alpha=$alpha lr=$lr gradient_checkpointing=$gc" \
    sbatch --parsable --job-name="$tag" --partition=long --gres="$gres" \
      --mem="$mem" --cpus-per-task=4 --time=02:00:00 \
      --dependency="afterok:${PREFETCH}" scripts/_b_learnability_job.sh)
  JOBS+=("$id")
  echo "$tag -> $id"
}

submit_cell b-learn-r16 lora 16 32 3.0e-4 gpu:a100:1 64G False
submit_cell b-learn-r256 lora 256 512 1.0e-4 gpu:a100:1 64G False
submit_cell b-learn-full full 0 0 3.0e-5 gpu:a100l:1 96G True

IFS=:
DEPS="${JOBS[*]}"
unset IFS
GATE=$(sbatch --parsable --dependency="afterany:${DEPS}" \
  --partition=long-cpu --cpus-per-task=2 --mem=8G --time=01:00:00 \
  scripts/_b_learnability_gate_job.sh)
echo "learnability gate -> $GATE"

mkdir -p results/recoverable_forgetting
echo "$PREFETCH ${JOBS[*]} $GATE" \
  > results/recoverable_forgetting/phase_b_pilot_jobs.txt
