#!/usr/bin/env bash
# Train the JEPA world model for 3 seeds (paper: mean +/- s.e. over 3 seeds). ~1 h per seed on M3 Ultra MPS.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTORCH_ENABLE_MPS_FALLBACK=1
CONFIG=${CONFIG:-configs/default.yaml}
for seed in ${SEEDS:-0 1 2}; do
  python -m jepa_maze.train --config "$CONFIG" --seed "$seed"
done
