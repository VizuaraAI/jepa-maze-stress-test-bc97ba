#!/usr/bin/env bash
# Run the three stress strategies for one trained seed and print the paper tables.
#   SEED=0 BUDGET=2000 bash scripts/stress_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTORCH_ENABLE_MPS_FALLBACK=1
SEED=${SEED:-0}
CKPT=${CKPT:-runs/default/seed${SEED}/model.pt}
BUDGET=${BUDGET:-2000}
for s in eval random adaptive; do
  python -m jepa_maze.stress_test --ckpt "$CKPT" --strategy "$s" --budget "$BUDGET"
done
python -m jepa_maze.analyze --dir "$(dirname "$CKPT")/stress"
