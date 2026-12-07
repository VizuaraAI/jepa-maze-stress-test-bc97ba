"""Turn stress-test CSVs into the three paper tables (markdown), with bootstrap 95% CIs.

    python -m jepa_maze.analyze --dir runs/default/seed0/stress

Table 1 (detector): from eval.csv. Logistic models are scored with 5-fold cross-validated
predictions so that "difficulty + e_pred" is not rewarded for overfitting.
Table 2 (search):   from random.csv and adaptive.csv.
Table 3 (attribution): from eval.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DIFF = ["path_len", "dead_ends", "maze_size"]
PREDICTORS = {
    "Shortest-path length only": ["path_len"],
    "Difficulty features (Diff.)": DIFF,
    "e_plan (terminal cost)": ["e_plan"],
    "e_gauss (prior deviation)": ["e_gauss"],
    "e_pred (prediction error)": ["e_pred"],
    "Diff. + e_pred": DIFF + ["e_pred"],
    "Diff. + all signals": DIFF + ["e_pred", "e_gauss", "e_plan"],
}


def scores(df: pd.DataFrame, cols: list[str], seed: int = 0) -> np.ndarray:
    """Failure score: the raw feature if single, else CV logistic probability."""
    y = (~df["success"].astype(bool)).astype(int).to_numpy()
    X = df[cols].to_numpy(dtype=float)
    if len(cols) == 1:
        return X[:, 0]
    n_splits = int(min(5, np.bincount(y, minlength=2).min()))
    if n_splits < 2:
        return np.zeros(len(y))
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return cross_val_predict(clf, X, y, cv=n_splits, method="predict_proba")[:, 1]


def boot_metric(y, s, fn, n_boot=1000, seed=0):
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            vals.append(fn(y[idx], s[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(fn(y, s)), float(lo), float(hi)


def fnr_at_flag_rate(y, s, rate=0.10):
    thr = np.quantile(s, 1 - rate)
    flagged = s >= thr
    return float(((y == 1) & ~flagged).sum() / max((y == 1).sum(), 1))


def fmt(v, lo, hi, scale=100):
    return "n/a" if np.isnan(v) else f"{scale * v:.1f} [{scale * lo:.1f}, {scale * hi:.1f}]"


def detector_table(df: pd.DataFrame) -> str:
    rows = ["| Predictor | AUROC (no shift) | AUROC (shifted) | AUPRC (shifted) | FNR @ 10% flagged |",
            "|---|---|---|---|---|"]
    none, shifted = df[df.shift_kind == "none"], df[df.shift_kind != "none"]
    for name, cols in PREDICTORS.items():
        cells = []
        for part, fn in ((none, roc_auc_score), (shifted, roc_auc_score), (shifted, average_precision_score)):
            y = (~part["success"].astype(bool)).astype(int).to_numpy()
            cells.append(fmt(*boot_metric(y, scores(part, cols), fn)) if len(part) else "n/a")
        y = (~shifted["success"].astype(bool)).astype(int).to_numpy()
        cells.append(f"{100 * fnr_at_flag_rate(y, scores(shifted, cols)):.1f}" if len(shifted) else "n/a")
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def search_table(stress_dir: Path) -> str:
    rows = ["| Budget | Strategy | Failures found | Distinct types | Rarest type (-log10 p) |", "|---|---|---|---|---|"]
    for strat in ("random", "adaptive"):
        f = stress_dir / f"{strat}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        rarity = json.loads((stress_dir / f"{strat}_rarity.json").read_text())
        rarest = max((r["rarity"] for r in rarity), default=float("nan"))
        rows.append(f"| {len(df)} | {strat} | {int((~df.success.astype(bool)).sum())} | {len(rarity)} | {rarest:.2f} |")
    return "\n".join(rows)


def attribution_table(df: pd.DataFrame) -> str:
    rows = ["| Shift | Success (%) | Model fault (%) | Cost fault (%) | Search/goal fault (%) | Gate AUROC e_pred (model / other) |",
            "|---|---|---|---|---|---|"]
    for kind in ("none", "colour", "wall", "goal"):
        part = df[df.shift_kind == kind]
        if part.empty:
            continue
        n = len(part)
        pct = lambda m: 100 * m.sum() / n  # noqa: E731
        a = part["attribution"]
        succ = part["success"].astype(bool)
        aucs = []
        for cls in (["model"], ["cost", "search_or_goal"]):
            sub = part[succ | a.isin(cls)]
            y = (~sub["success"].astype(bool)).astype(int).to_numpy()
            aucs.append(f"{100 * roc_auc_score(y, sub['e_pred']):.1f}" if len(np.unique(y)) == 2 else "n/a")
        rows.append(f"| {kind} | {pct(succ):.1f} | {pct(a == 'model'):.1f} | {pct(a == 'cost'):.1f} | "
                    f"{pct(a == 'search_or_goal'):.1f} | {aucs[0]} / {aucs[1]} |")
    return "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="the stress/ directory next to model.pt")
    args = ap.parse_args(argv)
    d = Path(args.dir)
    parts = []
    if (d / "eval.csv").exists():
        ev = pd.read_csv(d / "eval.csv")
        parts += ["## Table 1: failure prediction before execution", detector_table(ev),
                  "## Table 3: attribution by shift", attribution_table(ev)]
    parts += ["## Table 2: failure search at equal budget", search_table(d)]
    text = "\n\n".join(parts) + "\n"
    (d / "tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
