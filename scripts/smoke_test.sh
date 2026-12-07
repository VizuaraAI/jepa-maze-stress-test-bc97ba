#!/usr/bin/env bash
# Two-minute end-to-end check: tests, tiny training run, all three stress strategies, tables.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTORCH_ENABLE_MPS_FALLBACK=1
python -m pytest -q tests
python -m jepa_maze.train --config configs/smoke.yaml
for s in eval random adaptive; do
  python -m jepa_maze.stress_test --ckpt runs/smoke/seed0/model.pt --strategy "$s"
done
python -m jepa_maze.analyze --dir runs/smoke/seed0/stress
echo "Smoke test passed. Numbers are meaningless at this size; the point is that every stage runs."
