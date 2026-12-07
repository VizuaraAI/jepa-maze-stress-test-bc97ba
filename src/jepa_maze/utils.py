"""Device selection (MPS first), config loading, seeding and checkpoint helpers."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def get_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_config(path: str | os.PathLike) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_checkpoint(model, cfg: dict, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": cfg}, path)


def load_model(path: str | os.PathLike, device: torch.device):
    from .model import JEPAWorldModel

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    m = JEPAWorldModel(cfg["model"]["latent_dim"], cfg["model"]["hidden"], cfg["maze"]["img_size"])
    m.load_state_dict(ckpt["state_dict"])
    return m.to(device).eval(), cfg
