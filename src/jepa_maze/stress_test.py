"""Run the planner on sampled tasks, record gate signals, difficulty features and outcomes.

    python -m jepa_maze.stress_test --ckpt runs/default/seed0/model.pt --strategy eval
    python -m jepa_maze.stress_test --ckpt runs/default/seed0/model.pt --strategy random
    python -m jepa_maze.stress_test --ckpt runs/default/seed0/model.pt --strategy adaptive

Strategies: eval (balanced over shifts, for the detector table), random (samples p0, the
search baseline), adaptive (cross-entropy importance sampling). Each writes a CSV with one row
per episode plus a rarity ranking of failure types.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .gate import gate_signals
from .maze import MazeTask, difficulty_features
from .planner import Planner, PlannerConfig, attribute
from .search import Proposal, rarity_table, shift_options
from .utils import get_device, load_model, seed_everything


def run_one(model, pcfg, device, sample, cfg, rng, do_attr) -> dict:
    task = MazeTask(sample["grid"], sample["start"], sample["goal"], sample["shift"],
                    img_size=cfg["maze"]["img_size"], cell_px=cfg["maze"]["cell_px"])
    gates = gate_signals(model, task, cfg["gate"]["warmup"], device, rng)
    ep_seed = int(rng.integers(2**31 - 1))
    res = Planner(model, pcfg, device, "latent").run_episode(task, np.random.default_rng(ep_seed))
    rec = {
        "layout_seed": sample["layout_seed"], "size_idx": sample["size_idx"], "shift_idx": sample["shift_idx"],
        "shift_kind": sample["shift"].kind, "shift_mag": sample["shift"].magnitude,
        "start": list(map(int, task.start)), "goal": list(map(int, task.goal)), "dist_bin": sample["dist_bin"],
        "weight": sample["weight"], **difficulty_features(task.grid, task.start, task.goal), **gates,
        "e_plan": res["plan_cost"], "success": res["success"], "steps": res["steps"], "final_dist": res["final_dist"],
    }
    rec["attribution"] = "none" if res["success"] else (
        attribute(model, pcfg, device, task, ep_seed) if do_attr else "na")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--strategy", choices=["eval", "random", "adaptive"], default="random")
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-attribute", action="store_true")
    args = ap.parse_args(argv)

    device = get_device("auto")
    model, cfg = load_model(args.ckpt, device)
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    pcfg = PlannerConfig(**cfg["planner"])
    s = cfg["search"]
    budget = args.budget or s["budget"]
    do_attr = s.get("attribute", True) and not args.no_attribute
    options = shift_options(cfg["shifts"])
    p_none = cfg["natural_distribution"]["p_no_shift"]
    make = {"eval": Proposal.balanced, "random": Proposal.natural, "adaptive": Proposal.natural}
    prop = make[args.strategy](cfg["maze"]["sizes"], options, p_none)

    records, batch = [], []
    for i in tqdm(range(budget), desc=args.strategy):
        rec = run_one(model, pcfg, device, prop.sample(rng), cfg, rng, do_attr)
        records.append(rec)
        batch.append(rec)
        if args.strategy == "adaptive" and len(batch) == s["batch"]:
            prop.ce_update(batch, s["ce_alpha"], s["floor"])
            batch = []

    out = Path(args.ckpt).parent / "stress"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out / f"{args.strategy}.csv", index=False)
    ranking = rarity_table(records) if args.strategy != "eval" else []
    (out / f"{args.strategy}_rarity.json").write_text(json.dumps(ranking, indent=1))
    n_fail = sum(not r["success"] for r in records)
    print(f"{args.strategy}: {n_fail}/{budget} failures, {len(ranking)} failure types -> {out}")
    for r in ranking[:10]:
        print(f"  rarity {r['rarity']:.2f}  p={r['p_hat']:.2e}  n={r['count']:3d}  {r['type']}")


if __name__ == "__main__":
    main()
