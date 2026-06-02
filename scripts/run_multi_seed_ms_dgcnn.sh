#!/usr/bin/env bash
# Multi-seed training for paper statistics (mean ± std over runs).
# Usage: from repo root:
#   bash scripts/run_multi_seed_ms_dgcnn.sh [test_area] [seed1 seed2 ...]
# Example:
#   bash scripts/run_multi_seed_ms_dgcnn.sh 5 1 2 3 4 5

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

AREA="${1:-5}"
shift || true
if [[ $# -eq 0 ]]; then
  SEEDS=(1 2 3)
else
  SEEDS=("$@")
fi

for s in "${SEEDS[@]}"; do
  NAME="ms_dgcnn_a${AREA}_s${s}"
  echo "========== seed=$s exp=$NAME =========="
  python3 train.py --test_area "$AREA" --seed "$s" --exp_name "$NAME"
done

echo "Done. Collect best mIoU from each outputs/ms_dgcnn_a${AREA}_s*/run.log (grep Test)."
