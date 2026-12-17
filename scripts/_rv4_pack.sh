#!/bin/bash
# Second-panel controls on one 4-GPU short-unkillable job; each GPU works through its own queue. Finished runs are skipped.
set -uo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"; mkdir -p logs/rv4
run() { g=$1; shift; CUDA_VISIBLE_DEVICES=$g "$RF_PYTHON" -m recoverable_forgetting.resub_review "$@" > "logs/rv4/$1-$3-$5-$SLURM_JOB_ID.out" 2>&1; }
worker() { rc=0
  case $1 in
    0) for s in 42 43 44 46 47; do run 0 chatrandom --pair qwen --seed $s || rc=1; done;;
    1) for s in 42 43 44 46 47; do run 1 chatrandom --pair llama --seed $s || rc=1; done;;
    2) for s in 42 43 44 46 47; do run 2 labelmask --cell dbp_lora --seed $s || rc=1; done;;
    3) for s in 42 43 44 46 47; do run 3 labelmask --cell agn_lora --seed $s || rc=1; done;;
  esac; return $rc; }
pids=(); for i in 0 1 2 3; do worker $i & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; exit $rc
