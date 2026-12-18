#!/bin/bash
# One map cell and seed end to end: map protocol (full), restorers (rest), held-out function (util).
set -uo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"; mkdir -p logs/rev; c=$1; s=$2
"$RF_PYTHON" -m recoverable_forgetting.resub_map full --cell $c --seed $s > logs/rev/full-$c-$s.out 2>&1 &&
"$RF_PYTHON" -m recoverable_forgetting.resub_map rest --cell $c --seed $s > logs/rev/rest-$c-$s.out 2>&1 &&
"$RF_PYTHON" -m recoverable_forgetting.resub_revision util --cell $c --seed $s > logs/rev/util-$c-$s.out 2>&1
