#!/bin/bash
# Pack the result JSONs (no checkpoints) to send back: handoff_results.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."
R=results/recoverable_forgetting
find $R/resub_review/crossed $R/resub_map/dose_* -name "*.json" -not -path "*/checkpoints/*" 2>/dev/null \
  | tar -czf handoff_results.tar.gz -T -
echo "wrote handoff_results.tar.gz ($(tar -tzf handoff_results.tar.gz | wc -l) files)"
