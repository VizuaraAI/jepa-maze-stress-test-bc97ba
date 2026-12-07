"""Pre-execution gate signals, all computed BEFORE the first planned action runs.

The agent is assumed to have observed a short warm-up window of h transitions that ended at the
start cell (we build it as a reversed non-bumping random walk from the start, so it is a real
path through the current maze, rendered under the current shift).
"""
from __future__ import annotations

import numpy as np
import torch

from .data import obs_to_tensor
from .maze import ACTIONS, INVERSE_ACTION, MazeTask, step


def warmup_history(task: MazeTask, h: int, rng: np.random.Generator):
    """Return positions p_0..p_h (p_h == start) and actions a_0..a_{h-1} with step(p_k, a_k) = p_{k+1}."""
    pos, back_pos, back_act = task.start, [task.start], []
    for _ in range(h):
        valid = [a for a in range(4) if task.grid[pos[0] + ACTIONS[a][0], pos[1] + ACTIONS[a][1]] == 0]
        a = int(rng.choice(valid))
        pos = step(task.grid, pos, a)
        back_pos.append(pos)
        back_act.append(a)
    positions = back_pos[::-1]
    actions = [int(INVERSE_ACTION[a]) for a in back_act[::-1]]
    return positions, actions


@torch.no_grad()
def gate_signals(model, task: MazeTask, h: int, device, rng: np.random.Generator) -> dict:
    positions, actions = warmup_history(task, h, rng)
    imgs = np.stack([task.obs(p) for p in positions] + [task.goal_obs()])
    z = model.encode(obs_to_tensor(imgs, device))
    z_hist, z_goal = z[:-1], z[-1:]
    a = torch.as_tensor(actions, device=device)
    z_pred = model.predictor(z_hist[:-1], a)
    e_pred = (z_pred - z_hist[1:]).norm(dim=-1).mean().item()
    d = z.shape[-1]
    # SIGReg pushes embeddings toward N(0, I): E||z||^2 = d. Deviation from that is a free OOD score.
    e_gauss = 0.5 * (abs(z_hist[-1].pow(2).sum().item() / d - 1) + abs(z_goal.pow(2).sum().item() / d - 1))
    return {"e_pred": e_pred, "e_gauss": e_gauss}
