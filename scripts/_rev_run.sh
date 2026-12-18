#!/bin/bash
# Revision runs (external reviews, 2026-12-17), MODE:CELL:SEED each. One GPU: in sequence. Several GPUs: one per GPU.
set -uo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"; mkdir -p logs/rev; rc=0
one() { IFS=: read -r m c s <<< "$1"; "$RF_PYTHON" -m recoverable_forgetting.resub_revision $m --cell $c --seed $s > "logs/rev/$m-$c-$s-$SLURM_JOB_ID.out" 2>&1; }
if [ "$#" -gt 1 ] && [ "${SLURM_GPUS_ON_NODE:-1}" -gt 1 ]; then
  i=0; p=(); for a in "$@"; do CUDA_VISIBLE_DEVICES=$i one "$a" & p+=($!); i=$((i+1)); done
  for q in "${p[@]}"; do wait $q || rc=1; done
else for a in "$@"; do one "$a" || rc=1; done; fi
exit $rc
