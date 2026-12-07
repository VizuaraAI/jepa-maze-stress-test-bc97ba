# jepa-maze-stress-test

**Stress testing a JEPA maze planner: does latent prediction error warn before planning fails?**

Starter code for Ratnavarma's research project (Vizuara, Build JEPA from Scratch). It is a changed
version of JEPA course problem 5: a small LeWorldModel-style JEPA world model trained on
reward-free random play in 2D grid mazes, a CEM planner in latent space, and a stress-testing
harness that asks three questions:

1. **Where and how rarely does the planner fail?** Search over start/goal pairs, maze layouts and
   three named observation shifts (colour change, wall thickness, moved goal marker), with random
   sampling versus adaptive cross-entropy importance sampling at equal budget. Each failure type
   gets a rarity score: `-log10 p` under the natural task distribution.
2. **Does latent prediction error act as a gate before execution?** Prediction error on a short
   warm-up window is compared against difficulty baselines (shortest-path length, dead ends,
   maze size), with AUROC and cross-validated logistic regression plus bootstrap CIs.
3. **Model or planner?** Every failure is rerun with true dynamics (same latent cost) and with
   true dynamics plus BFS cost. That splits failures into model, cost and search/goal faults.

Everything runs on **Apple silicon (PyTorch MPS)**, on **free Colab**, and on CPU. No dataset
download: mazes are generated procedurally from seeds and rendered on the fly.

## Setup

```bash
# Mac (Apple silicon), Python 3.10+
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # or: pip install -e .
python -c "import torch; print(torch.backends.mps.is_available())"   # should print True
```

Colab: open `notebooks/colab_quickstart.ipynb`, or run `bash scripts/colab_setup.sh`.

## Run

```bash
bash scripts/smoke_test.sh               # 1. ~2 min: tests + tiny end-to-end run (numbers meaningless)
bash scripts/train.sh                    # 2. train the world model (3 seeds; SEEDS="0" for one)
SEED=0 BUDGET=2000 bash scripts/stress_test.sh   # 3. eval/random/adaptive search + paper tables
```

Single commands, if you prefer:

```bash
export PYTHONPATH=src
python -m jepa_maze.train --config configs/default.yaml --seed 0
python -m jepa_maze.stress_test --ckpt runs/default/seed0/model.pt --strategy eval
python -m jepa_maze.stress_test --ckpt runs/default/seed0/model.pt --strategy adaptive --budget 500
python -m jepa_maze.analyze --dir runs/default/seed0/stress      # writes tables.md
```

Outputs land in `runs/<config>/seed<k>/`: `model.pt`, `train_log.json`, and `stress/` with one
CSV per strategy, rarity rankings (`*_rarity.json`) and `tables.md` (Tables 1 to 3 of the paper).

## Layout

```
configs/default.yaml     every hyperparameter, each maps to a sentence in the paper's Method
configs/smoke.yaml       tiny config for quick checks
src/jepa_maze/
  maze.py                maze generation, BFS, dead ends, rendering, named shifts, MazeTask
  data.py                reward-free random-play dataset (rendered on the fly)
  model.py               CNN encoder, action-conditioned predictor, SIGReg, JEPA loss
  planner.py             CEM planner; latent / true_latent / true_bfs modes; attribute()
  gate.py                warm-up history and pre-execution gate signals (e_pred, e_gauss)
  search.py              p0, proposals, adaptive CE update with floor, rarity table
  train.py               entry point: train the world model
  stress_test.py         entry point: run a search strategy, log one row per episode
  analyze.py             entry point: CSVs -> markdown versions of the paper tables
scripts/                 smoke_test.sh, train.sh, stress_test.sh, colab_setup.sh
experiments/log_template.md   experiment log whose rows map to the paper tables
tests/test_smoke.py      fast CPU tests (pytest -q)
```

## Notes and known limits

- Attribution reruns (`true_latent` mode) render every imagined step, so they are the slowest
  part. Use `--no-attribute` for quick search sweeps and keep attribution for the `eval` set.
- The detector table uses `eval.csv` (balanced across shifts). Rarity estimates use `random.csv`
  and `adaptive.csv`, whose importance weights refer to the natural distribution `p0`.
- Not yet implemented (planned ablations): MPPI planner, ensemble disagreement `e_ens`.
  See `CLAUDE.md` for the order to add them.

## References

LeWorldModel (Maes et al., 2026, arXiv:2603.19312), LeJEPA (Balestriero and LeCun, 2025,
arXiv:2511.08544), PLDM (Sobal et al., 2025, arXiv:2502.14819), adaptive stress testing
(Lee et al., 2020, arXiv:1811.02188). Full list in the paper draft's `references.bib`.
