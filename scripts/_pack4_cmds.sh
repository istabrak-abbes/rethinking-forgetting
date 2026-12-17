#!/bin/bash
# Run up to 4 single-GPU python-module commands in parallel inside one 4-GPU job
# (short-unkillable requires >= 4 GPUs per job). CMDFILE: one "module args..." per line.
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/resub-%x-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/resub-%x-%j.err
set -uo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
i=0; pids=()
while read -r line; do
  [ -z "$line" ] && continue
  tag=$(echo "$line" | tr ' ' '_' | tr -cd 'A-Za-z0-9_.-' | cut -c1-80)
  CUDA_VISIBLE_DEVICES=$i "$RF_PYTHON" -m $line > "logs/resub-pack-$tag-$SLURM_JOB_ID.log" 2>&1 &
  pids+=($!); i=$((i+1))
done < "${CMDFILE:?}"
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; exit $rc
