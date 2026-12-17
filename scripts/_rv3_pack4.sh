#!/bin/bash
# Up to 4 map cells (full, then restorers) in one 4-GPU short-unkillable job.  Args: CELL:SEED ...
# Resumable: finished stages are skipped, so a timed-out pack can simply be resubmitted.
set -uo pipefail
cd /network/scratch/i/istabrak.abbes/rethink_forgetting
i=0; pids=()
for cs in "$@"; do
  CUDA_VISIBLE_DEVICES=$i bash scripts/_rv3_cell.sh "${cs%%:*}" "${cs##*:}" > "logs/rv3/pack-${cs%%:*}-${cs##*:}-$SLURM_JOB_ID.out" 2>&1 &
  pids+=($!); i=$((i+1))
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; exit $rc
