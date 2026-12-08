#!/bin/bash
# Race local vs lab-chandar runs of the acqfix generative calibration.
# For each (task, seed): whichever result JSON appears first wins; the other copy is killed/cancelled.
cd /network/scratch/i/istabrak.abbes/rethink_forgetting
source scripts/env.sh
G=results/recoverable_forgetting/rebuttal_20261110/generative
res() { echo "$G/$1/realknow_interaction/llama-3.2-3b__realknow_interaction_seed$2.json"; }
local_pid() { pgrep -f "^$RF_PYTHON -m recoverable_forgetting.rebuttal_exps generative --task $1 .*--seed $2 --tag $1_s800_lr0.001_acqfix_calib"; }
while :; do
  left=0
  for t in alpaca gsm8k; do for s in 80 81; do
    L=$(res ${t}_s800_lr0.001_acqfix_calib $s); C=$(res ${t}_s800_lr0.001_acqfix_slurm_calib $s)
    job=rb-acq-$t-$s
    if [ -f "$L" ]; then
      squeue -u $USER -h -n $job -o %i | xargs -r scancel && echo "$(date +%T) $t/$s: local won"
      continue
    fi
    if [ -f "$C" ]; then
      p=$(local_pid $t $s); [ -n "$p" ] && kill $p && echo "$(date +%T) $t/$s: cluster won, killed local $p"
      # local chain stops after a kill; start local seed 81 if it is still needed
      if [ $s = 80 ]; then
        L81=$(res ${t}_s800_lr0.001_acqfix_calib 81); C81=$(res ${t}_s800_lr0.001_acqfix_slurm_calib 81)
        if [ ! -f "$L81" ] && [ ! -f "$C81" ] && [ -z "$(local_pid $t 81)" ] && ! pgrep -f "rebuttal_exps generative --task $t .*--seed 80 --tag ${t}_s800_lr0.001_acqfix_calib" >/dev/null; then
          nohup $RF_PYTHON -m recoverable_forgetting.rebuttal_exps generative --task $t --steps 800 --lr 1e-3 --stop-after-b --seed 81 --tag ${t}_s800_lr0.001_acqfix_calib >> logs/rebuttal_gen_acqfix_${t}_81.log 2>&1 &
          echo "$(date +%T) $t/81: started local copy"; sleep 20
        fi
      fi
      continue
    fi
    left=$((left+1))
  done; done
  [ $left = 0 ] && break
  sleep 60
done
echo "$(date +%T) all 4 conditions done"
