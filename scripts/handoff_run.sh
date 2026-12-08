#!/bin/bash
# Run the handoff experiments (no Slurm required; one GPU per command).
#
#   bash scripts/handoff_run.sh setup                 # once: question sets + dose conditions
#   bash scripts/handoff_run.sh crossed SEED          # crossed cell, LoRA acquisition -> full interference
#   bash scripts/handoff_run.sh dose CELL SEED        # one dose cell: full factorial, then restorers
#   bash scripts/handoff_run.sh list                  # print every command, one per line
#
# Seeds: 42 43 44 46 47.  Dose cells: dose_alp_s{100,200,400,1600}, dose_fdbp_s{100,200,800,1600}.
# Each command is independent and resumable (it skips runs whose result JSON already exists),
# so the list can be spread over any scheduler.  See HANDOFF.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${RF_PYTHON:-python}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SEEDS="42 43 44 46 47"
DOSES="dose_alp_s100 dose_alp_s200 dose_alp_s400 dose_alp_s1600 dose_fdbp_s100 dose_fdbp_s200 dose_fdbp_s800 dose_fdbp_s1600"
R=results/recoverable_forgetting

case "${1:-}" in
  setup)
    # Use exactly our question sets (A, B, C per seed), so results are comparable.
    mkdir -p $R/resub_map/_splits $R/realknow_llama3b_interaction/realknow_memory
    cp handoff/splits/*.json $R/resub_map/_splits/
    cp handoff/splits/*.json $R/realknow_llama3b_interaction/realknow_memory/
    # Fixed (not gated) dose conditions
    $PY - <<'EOF'
from recoverable_forgetting import resub_map as m
from recoverable_forgetting.rebuttal_exps import atomic_write
for c, s in m.CELLS.items():
    if s.get("dose"):
        atomic_write(m.OUT / c / "chosen.json", {"cond": s["grid"][0], "status": "dose (fixed, not gated)"})
print("setup done")
EOF
    ;;
  crossed)
    $PY -m recoverable_forgetting.resub_review crossed --acq lora --interf full --seed "$2" ;;
  dose)
    $PY -m recoverable_forgetting.resub_map full --cell "$2" --seed "$3"
    $PY -m recoverable_forgetting.resub_map rest --cell "$2" --seed "$3" ;;
  list)
    for s in $SEEDS; do echo "bash scripts/handoff_run.sh crossed $s"; done
    for c in $DOSES; do for s in $SEEDS; do echo "bash scripts/handoff_run.sh dose $c $s"; done; done ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
