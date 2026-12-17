#!/bin/bash
# Run up to 4 single-GPU restorer runs in parallel inside one 4-GPU job (short-unkillable needs >=4 GPUs).
# Usage (via sbatch): ARGS="dose_fdbp_s200:42 dose_fdbp_s200:43 ..." scripts/_pack4.sh
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/resub-%x-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/resub-%x-%j.err
set -uo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
i=0; pids=()
for cs in ${ARGS:?}; do
  cell=${cs%%:*}; seed=${cs##*:}
  CUDA_VISIBLE_DEVICES=$i "$RF_PYTHON" -m recoverable_forgetting.resub_map rest --cell "$cell" --seed "$seed" \
    > "logs/resub-pack-$cell-$seed-$SLURM_JOB_ID.log" 2>&1 &
  pids+=($!); i=$((i+1))
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; exit $rc
