#!/bin/bash
# One or more pretrained-fact dose runs, TASK:STEPS:SEED each. One GPU: in sequence. Several GPUs: one per GPU.
set -uo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"; mkdir -p logs/pt
one() { IFS=: read -r t s e <<< "$1"; "$RF_PYTHON" -m recoverable_forgetting.resub_pretrained --task $t --steps $s --seed $e > "logs/pt/$t-$s-$e-$SLURM_JOB_ID.out" 2>&1; }
rc=0
if [ "$#" -gt 1 ] && [ "${SLURM_GPUS_ON_NODE:-1}" -gt 1 ]; then
  i=0; p=(); for a in "$@"; do CUDA_VISIBLE_DEVICES=$i one "$a" & p+=($!); i=$((i+1)); done
  for q in "${p[@]}"; do wait $q || rc=1; done
else for a in "$@"; do one "$a" || rc=1; done; fi
exit $rc
