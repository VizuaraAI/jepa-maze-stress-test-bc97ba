"""Train the JEPA world model on reward-free random play.

    python -m jepa_maze.train --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import RandomPlayDataset, to_float
from .model import JEPAWorldModel
from .utils import get_device, load_config, save_checkpoint, seed_everything


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--steps", type=int, default=None, help="override train.steps")
    ap.add_argument("--seed", type=int, default=None, help="override seed")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.steps is not None:
        cfg["train"]["steps"] = args.steps
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed_everything(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    out = Path(cfg["out_dir"]) / f"seed{cfg['seed']}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"device={device}  out={out}")

    d, m, t = cfg["data"], cfg["model"], cfg["train"]
    ds = RandomPlayDataset(
        d["n_layouts"], d["episodes_per_layout"], d["episode_len"], d["seq_len"],
        cfg["maze"]["sizes"], cfg["maze"]["img_size"], cfg["maze"]["cell_px"], seed=cfg["seed"],
    )
    print(f"random-play windows: {len(ds):,}")
    dl = DataLoader(ds, batch_size=t["batch_size"], shuffle=True, drop_last=True, num_workers=d["num_workers"])

    model = JEPAWorldModel(m["latent_dim"], m["hidden"], cfg["maze"]["img_size"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["steps"])

    step, t0, log = 0, time.time(), []
    while step < t["steps"]:
        for obs, act in dl:
            obs, act = to_float(obs).to(device), act.to(device)
            loss, parts = model.loss(obs, act, m["sigreg_weight"], m["sigreg_projections"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % t["log_every"] == 0 or step == 1:
                rec = {"step": step, "loss": loss.item(), **parts, "min": (time.time() - t0) / 60}
                log.append(rec)
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
            if step % t["ckpt_every"] == 0:
                save_checkpoint(model, cfg, out / "model.pt")
            if step >= t["steps"]:
                break

    save_checkpoint(model, cfg, out / "model.pt")
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out / 'model.pt'}")


if __name__ == "__main__":
    main()
