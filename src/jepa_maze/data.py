"""Reward-free random-play data.

Nothing is downloaded: layouts are generated procedurally from seeds. We store only grid
layouts, agent positions and actions (a few MB), and render images on the fly, so the dataset
fits easily in memory on a laptop or on free Colab.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .maze import N_ACTIONS, NO_SHIFT, generate_maze, free_cells, render, step


class RandomPlayDataset(Dataset):
    """Sequences (o_0..o_L, a_0..a_{L-1}) cut from uniformly random episodes.

    No rewards and no goals are used. Each episode draws a goal marker at a random free cell,
    which is only a visual landmark during training."""

    def __init__(
        self,
        n_layouts: int,
        episodes_per_layout: int,
        episode_len: int,
        seq_len: int,
        sizes=(9, 13, 17),
        img_size: int = 64,
        cell_px: int = 8,
        seed: int = 0,
    ):
        rng = np.random.default_rng(seed)
        self.seq_len, self.img_size, self.cell_px = seq_len, img_size, cell_px
        self.grids, self.episodes = [], []
        for _ in range(n_layouts):
            size = int(rng.choice(sizes))
            grid = generate_maze(size, rng)
            gi = len(self.grids)
            self.grids.append(grid)
            cells = free_cells(grid)
            for _ in range(episodes_per_layout):
                pos = tuple(cells[rng.integers(len(cells))])
                marker = tuple(cells[rng.integers(len(cells))])
                acts = rng.integers(0, N_ACTIONS, size=episode_len)
                traj = [pos]
                for a in acts:
                    pos = step(grid, pos, int(a))
                    traj.append(pos)
                self.episodes.append((gi, np.array(traj, dtype=np.int64), acts.astype(np.int64), marker))
        n_windows = episode_len - seq_len + 1
        self.index = [(e, t) for e in range(len(self.episodes)) for t in range(n_windows)]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i):
        e, t = self.index[i]
        gi, traj, acts, marker = self.episodes[e]
        grid = self.grids[gi]
        frames = [
            render(grid, traj[t + k], marker, NO_SHIFT, self.img_size, self.cell_px)
            for k in range(self.seq_len + 1)
        ]
        obs = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()  # (L+1,3,H,W) uint8
        return obs, torch.from_numpy(acts[t: t + self.seq_len].copy())


def to_float(obs_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 [0,255] -> float in [-1, 1]."""
    return obs_uint8.float().div(127.5).sub(1.0)


def obs_to_tensor(obs: np.ndarray, device) -> torch.Tensor:
    """Single (H,W,3) or batched (B,H,W,3) uint8 numpy image(s) -> float tensor on device."""
    t = torch.from_numpy(np.ascontiguousarray(obs))
    if t.ndim == 3:
        t = t.unsqueeze(0)
    return to_float(t.permute(0, 3, 1, 2)).to(device)
