#!/bin/bash
# Submit the controlled pretraining-age x update-expressivity experiment.
#
# Usage:
#   bash scripts/submit_phase_olmo.sh discovery
#   bash scripts/submit_phase_olmo.sh expansion <dependency_job_id>
#
# Discovery:
#   ages {2.303T,3.095T}
#   operators {LoRA-r16, LoRA-r256, full AdamW}
#   2 learning rates/operator x {acquired,novice,exposure} x seed42
#   all GPU work is canary-gated; final aggregation runs on long-cpu.
#
# Expansion (submit only after discovery GO):
#   ages {1.502T,2.303T,2.667T,3.095T}
#   3 seeds x 3 operators x 3 branches at selected learning rates.
set -euo pipefail
cd /network/scratch/i/istabrak.abbes/rethink_forgetting
source scripts/env.sh

MODE=${1:?usage: submit_phase_olmo.sh <discovery|expansion> [dependency_job_id]}
CONFIG=configs/phase_olmo.yaml
DISCOVERY_REVS=(
  step549000-tokens2303B
  step738020-tokens3095B
)
ALL_REVS=(
  step358000-tokens1502B
  step549000-tokens2303B
  step635850-tokens2667B
  step738020-tokens3095B
)
BRANCHES=(acquired novice exposure)

submit_cell () {
  local revision=$1 mode=$2 rank=$3 alpha=$4 lr=$5 branch=$6 seed=$7 dep=$8
  local op gres mem tlim gc
  if [[ "$mode" == "full" ]]; then
    op=full
    gres=gpu:a100l:1
    mem=96G
    # Discovery full-FT cells finish in about 25-31 minutes; retain a wide
    # safety margin while keeping the jobs eligible for scheduler backfill.
    tlim=12:00:00
    gc=True
  else
    op="r${rank}"
    gres=gpu:a100:1
    mem=64G
    # Observed OLMo LoRA cells finish in about 32-39 minutes; two hours keeps
    # a >3x margin and makes the matrix practical to backfill.
    tlim=02:00:00
    gc=False
  fi
  local tag="phase-${revision##*tokens}-${op}-${branch:0:3}-s${seed}"
  local dependency=()
  [[ -n "$dep" ]] && dependency=(--dependency="afterok:${dep}")
  CONFIG="$CONFIG" BRANCH="$branch" SEED="$seed" \
    EXTRA="model_revision=$revision finetune_mode=$mode lora_r=$rank lora_alpha=$alpha lr=$lr gradient_checkpointing=$gc" \
    sbatch --parsable --job-name="$tag" --partition=long --gres="$gres" \
      --mem="$mem" --cpus-per-task=4 --time="$tlim" \
      "${dependency[@]}" scripts/_phase_job.sh
}

join_by_colon () {
  local IFS=:
  echo "$*"
}

case "$MODE" in
  discovery)
    REV_CSV=$(IFS=,; echo "${DISCOVERY_REVS[*]}")
    PREFETCH=$(REVISIONS="$REV_CSV" sbatch --parsable --partition=long-cpu \
      --cpus-per-task=2 --mem=16G --time=12:00:00 scripts/_prefetch_olmo_job.sh)
    echo "prefetch -> $PREFETCH"

    CANARY=$(CONFIG=configs/phase_olmo_canary.yaml BRANCH=acquired SEED=42 \
      EXTRA="model_revision=${DISCOVERY_REVS[0]}" \
      sbatch --parsable --job-name=phase-olmo-canary --partition=long \
        --gres=gpu:a100:1 --mem=64G --cpus-per-task=4 --time=16:00:00 \
        --dependency="afterok:${PREFETCH}" scripts/_phase_job.sh)
    echo "canary -> $CANARY"

    JOBS=()
    for rev in "${DISCOVERY_REVS[@]}"; do
      for branch in "${BRANCHES[@]}"; do
        for lr in 1.0e-4 3.0e-4; do
          id=$(submit_cell "$rev" lora 16 32 "$lr" "$branch" 42 "$CANARY")
          JOBS+=("$id"); echo "$rev r16 lr=$lr $branch -> $id"
          id=$(submit_cell "$rev" lora 256 512 "$lr" "$branch" 42 "$CANARY")
          JOBS+=("$id"); echo "$rev r256 lr=$lr $branch -> $id"
        done
        for lr in 1.0e-5 3.0e-5; do
          id=$(submit_cell "$rev" full 0 0 "$lr" "$branch" 42 "$CANARY")
          JOBS+=("$id"); echo "$rev full lr=$lr $branch -> $id"
        done
      done
    done
    DEPS=$(join_by_colon "${JOBS[@]}")
    GATE=$(sbatch --parsable --dependency="afterany:${DEPS}" \
      --partition=long-cpu --cpus-per-task=2 --mem=8G --time=01:00:00 \
      scripts/_phase_gate_job.sh)
    echo "discovery gate -> $GATE"
    echo "$PREFETCH $CANARY ${JOBS[*]} $GATE" \
      > results/recoverable_forgetting/phase_olmo_discovery_jobs.txt
    ;;

  expansion)
    DEP=${2:?expansion requires the successful discovery gate job id}
    # Selected-rate defaults can be overridden after inspecting the discovery
    # Pareto envelopes.
    LORA16_LR=${PHASE_LORA16_LR:-1.0e-4}
    LORA256_LR=${PHASE_LORA256_LR:-1.0e-4}
    FULL_LR=${PHASE_FULL_LR:-3.0e-5}
    REV_CSV=$(IFS=,; echo "${ALL_REVS[*]}")
    PREFETCH=$(REVISIONS="$REV_CSV" sbatch --parsable --partition=long-cpu \
      --cpus-per-task=2 --mem=16G --time=18:00:00 \
      --dependency="afterok:${DEP}" scripts/_prefetch_olmo_job.sh)
    echo "expansion prefetch -> $PREFETCH"
    JOBS=()
    for rev in "${ALL_REVS[@]}"; do
      for seed in 1 2 42; do
        for branch in "${BRANCHES[@]}"; do
          for spec in \
            "lora 16 32 $LORA16_LR" \
            "lora 256 512 $LORA256_LR" \
            "full 0 0 $FULL_LR"; do
            read -r mode rank alpha lr <<<"$spec"
            id=$(submit_cell "$rev" "$mode" "$rank" "$alpha" "$lr" \
              "$branch" "$seed" "$PREFETCH")
            JOBS+=("$id")
            echo "$rev $mode r=$rank lr=$lr $branch s$seed -> $id"
          done
        done
      done
    done
    echo "$PREFETCH ${JOBS[*]}" \
      > results/recoverable_forgetting/phase_olmo_expansion_jobs.txt
    ;;

  *)
    echo "unknown mode: $MODE" >&2
    exit 2
    ;;
esac
