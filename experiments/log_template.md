# Experiment log

One row per run. Copy the block for each new run. Every run ID must appear in the paper's
results tables via the "Fills" column, so that each number in the paper traces back to a run.

## Run conventions

- Run ID: `YYYYMMDD-<short-name>-s<seed>` (for example `20261215-base-s0`).
- Always record the git commit hash and the config file used.
- Never overwrite a run directory; start a new run ID instead.

## Training runs (world model)

| Run ID | Date | Commit | Config | Seed | Steps | Final pred loss | Final SIGReg | Wall time (min) | Device (mps/cuda/cpu) | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| | | | configs/default.yaml | 0 | 15000 | | | | mps | |

## Table 1 rows: failure prediction before execution (from `stress/eval.csv`)

| Run ID | Predictor | AUROC no shift [95% CI] | AUROC shifted [95% CI] | AUPRC shifted | FNR @ 10% flagged | Fills |
|---|---|---|---|---|---|---|
| | Shortest-path length only | | | | | Tab. 1 row 1 |
| | Difficulty features (Diff.) | | | | | Tab. 1 row 2 |
| | e_plan (terminal cost) | | | | | Tab. 1 row 3 |
| | e_gauss (prior deviation) | | | | | Tab. 1 row 4 |
| | e_pred (prediction error) | | | | | Tab. 1 row 5 |
| | Diff. + e_pred | | | | | Tab. 1 row 6 |
| | Diff. + all signals | | | | | Tab. 1 row 7 |

Also record: likelihood-ratio test p-value for Diff. versus Diff. + e_pred: ______

## Table 2 rows: failure search at equal budget (from `stress/random.csv`, `stress/adaptive.csv`)

| Run ID | Budget B | Strategy | Failures found | Distinct types | Rarest type (-log10 p) | Top-3 failure types | Fills |
|---|---|---|---|---|---|---|---|
| | 500 | random | | | | | Tab. 2 row 1 |
| | 500 | adaptive | | | | | Tab. 2 row 2 |
| | 2000 | random | | | | | Tab. 2 row 3 |
| | 2000 | adaptive | | | | | Tab. 2 row 4 |
| | 8000 | random | | | | | Tab. 2 row 5 |
| | 8000 | adaptive | | | | | Tab. 2 row 6 |

## Table 3 rows: attribution by shift (from `stress/eval.csv`)

| Run ID | Shift | Success % | Model fault % | Cost fault % | Search/goal fault % | Gate AUROC (model / other) | Fills |
|---|---|---|---|---|---|---|---|
| | none | | | | | | Tab. 3 row 1 |
| | colour | | | | | | Tab. 3 row 2 |
| | wall | | | | | | Tab. 3 row 3 |
| | goal | | | | | | Tab. 3 row 4 |

## Ablations (Section 6)

| Run ID | What changed (one thing only) | Value | Key metric | Result | Fills |
|---|---|---|---|---|---|
| | planner horizon H | 8 / 16 / 32 | cost-fault % | | Sec. 6, Planner |
| | warm-up length h | 1 / 4 / 8 | gate AUROC shifted | | Sec. 6, Gate signal |
| | latent dim d | 32 / 64 / 128 | success %, gate AUROC | | Sec. 6, World model |
| | SIGReg weight lambda | 0.03 / 0.1 / 0.3 | success %, gate AUROC | | Sec. 6, World model |
| | data fraction | 25% / 50% / 100% | success %, gate AUROC | | Sec. 6, World model |
| | proposal floor | 0 / 0.02 / 0.1 | distinct types found | | Sec. 6, Search |

## Weekly note (3 lines, every Sunday)

- What I ran:
- What surprised me:
- What I will run next:
