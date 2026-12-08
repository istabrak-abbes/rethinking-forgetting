#!/bin/bash
# Fetch exact OLMo revisions once on the CPU partition before GPU jobs start.
# Required: REVISIONS (comma-separated).
#SBATCH --job-name=rf-olmo-fetch
#SBATCH --output=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/olmo-fetch-%j.out
#SBATCH --error=/network/scratch/i/istabrak.abbes/rethink_forgetting/logs/olmo-fetch-%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --partition=long-cpu
set -euo pipefail
source /network/scratch/i/istabrak.abbes/rethink_forgetting/scripts/env.sh
cd "$RF_ROOT"
mkdir -p logs
export HF_HUB_OFFLINE=0
export REVISIONS=${REVISIONS:?REVISIONS is required}

"$RF_PYTHON" - <<'PY'
import os
from huggingface_hub import snapshot_download

revisions = [item for item in os.environ["REVISIONS"].split(",") if item]
for revision in revisions:
    print(f"fetching allenai/OLMo-1B @ {revision}", flush=True)
    path = snapshot_download(
        repo_id="allenai/OLMo-1B",
        revision=revision,
        allow_patterns=[
            "*.json",
            "*.py",
            "*.safetensors",
            "tokenizer*",
            "special_tokens_map.json",
        ],
    )
    print(f"cached {revision} -> {path}", flush=True)
PY

