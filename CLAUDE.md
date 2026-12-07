# CLAUDE.md: instructions for the coding agent on this repo

## Project goal

Research code for a workshop paper: **"Does the World Model Know Before the Plan Fails? Stress
Testing a JEPA Maze Planner."** Target: an ICLR 2027 world-models workshop (deadline around
1 Feb 2027); backup RLC 2027. The researcher works about 10 hours a week, so prefer small,
reviewable changes that keep the pipeline runnable at every commit.

Core research question: does latent prediction error predict planning failure in a JEPA maze
planner **beyond simple maze difficulty** (shortest-path length, dead ends, maze size)? And where,
and how rarely, does the planner break?

## Hard constraints (agreed in writing, do not break)

1. **Must run on Apple silicon via PyTorch MPS**, with free Colab (CUDA) and CPU as fallbacks.
   Use `utils.get_device()`; never hard-code `cuda`. Keep `num_workers: 0` default on macOS.
   Avoid ops unsupported on MPS; `PYTORCH_ENABLE_MPS_FALLBACK=1` is set but should not be relied on in hot loops.
2. **Difficulty control is the point of the paper.** Any new gate signal must be evaluated against
   the difficulty-only baseline (`analyze.DIFF`), never alone.
3. **Named shifts only**: colour, wall, goal. Each shifted episode applies exactly one shift, so
   each failure traces back to one change. Do not add combined shifts without being asked.
4. **Gate signals must be computable before the first planned action executes.** No peeking at
   the executed trajectory.
5. World model training must stay under about one hour per seed on an M3 Ultra.

## Layout

- `src/jepa_maze/maze.py`: grid convention 1 = wall, 0 = free; actions 0 up, 1 down, 2 left, 3 right.
- `src/jepa_maze/model.py`: encoder + predictor + SIGReg. Loss = multi-step latent MSE + lambda * SIGReg.
- `src/jepa_maze/planner.py`: CEM; modes `latent`, `true_latent`, `true_bfs`; `attribute()` returns
  `model`, `cost`, or `search_or_goal`.
- `src/jepa_maze/gate.py`: warm-up history (reversed non-bumping walk ending at start) and signals.
- `src/jepa_maze/search.py`: `Proposal.natural/balanced`, `ce_update` (with floor), `rarity_table`.
- `src/jepa_maze/{train,stress_test,analyze}.py`: entry points (`python -m jepa_maze.<name>`).
- `configs/*.yaml`: all hyperparameters. New hyperparameters go in the config, not as constants.
- `experiments/log_template.md`: every run gets a row; rows map to paper Tables 1 to 3.

## Conventions

- Python 3.10+, type hints on public functions, docstrings that say *what the paper calls this*.
- Seeds everywhere: numpy `default_rng(seed)`, `seed_everything`. Results must be reproducible.
- Output: one row per episode in CSV; never aggregate before saving raw rows.
- Keep files small and readable in one sitting; no frameworks (no Lightning, no Hydra).
- Run `pytest -q` (with `PYTHONPATH=src`) and `bash scripts/smoke_test.sh` before declaring done.
- Never write placeholder numbers into the paper; the paper draft uses "XX.X" until a logged run fills it.

## Next steps, in order

1. Train `configs/default.yaml` seed 0 on MPS. Check: prediction loss falls, SIGReg stays bounded,
   and planning success on unshifted 9x9 mazes is clearly above zero. If success is near zero, first
   try a longer `seq_len` (multi-step loss) and a smaller `path_weight`, then a larger horizon.
2. Add a `plot_failures.py` that renders a failing maze with planned versus executed path
   (`run_episode` already returns `path`). Needed for the qualitative panel.
3. Add the likelihood-ratio test and Delta AUROC with bootstrap CI for Diff. vs Diff. + e_pred
   in `analyze.py` (Table 1 caption promises it).
4. Add MPPI as a second optimizer in `planner.py` (ablation, Section 6).
5. Add a 5-member predictor ensemble and the `e_ens` disagreement signal (ablation).
6. Sweep budgets 500 / 2000 / 8000 for random vs adaptive (Table 2) and the proposal floor ablation.
7. Aggregate over 3 seeds: mean and standard error for every table cell.

## Prior-work notes

The researcher's own related papers (two under review) must not be cited with details without
his explicit OK. Do not add them to `references.bib` or the README.
