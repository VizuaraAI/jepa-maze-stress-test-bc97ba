"""CEM planning over discrete action sequences, with three interchangeable rollout modes.

- "latent":       learned predictor rollouts, latent goal cost        (the system under test)
- "true_latent":  true simulator dynamics, same latent goal cost      (oracle 1: removes model error)
- "true_bfs":     true simulator dynamics, BFS distance-to-goal cost  (oracle 2: removes cost error)

Comparing the three on the same failing task attributes the failure to the model, the latent
cost, or the search (see attribute()).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .data import obs_to_tensor
from .maze import N_ACTIONS, MazeTask, bfs_distances, step


@dataclass
class PlannerConfig:
    horizon: int = 16
    samples: int = 256
    elites: int = 32
    iters: int = 5
    replan_every: int = 4
    smoothing: float = 0.2
    path_weight: float = 0.1
    max_steps_factor: int = 4


def cem(cost_fn, cfg: PlannerConfig, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Cross-entropy method over a factorized categorical distribution (H x A)."""
    probs = np.full((cfg.horizon, N_ACTIONS), 1.0 / N_ACTIONS)
    best_seq, best_cost = None, np.inf
    for _ in range(cfg.iters):
        u = rng.random((cfg.samples, cfg.horizon, 1))
        seqs = (u > np.cumsum(probs, axis=1)[None]).sum(-1).clip(0, N_ACTIONS - 1)
        costs = cost_fn(seqs)
        elite_idx = np.argsort(costs)[: cfg.elites]
        if costs[elite_idx[0]] < best_cost:
            best_cost, best_seq = float(costs[elite_idx[0]]), seqs[elite_idx[0]].copy()
        freq = np.stack([(seqs[elite_idx] == a).mean(0) for a in range(N_ACTIONS)], axis=-1)
        probs = (1 - cfg.smoothing) * freq + cfg.smoothing * probs
    return best_seq, best_cost


def _true_positions(task: MazeTask, pos, seqs: np.ndarray) -> np.ndarray:
    out = np.zeros(seqs.shape + (2,), dtype=np.int64)
    for i, seq in enumerate(seqs):
        p = pos
        for k, a in enumerate(seq):
            p = step(task.grid, p, int(a))
            out[i, k] = p
    return out


class Planner:
    def __init__(self, model, cfg: PlannerConfig, device, mode: str = "latent"):
        assert mode in ("latent", "true_latent", "true_bfs")
        self.model, self.cfg, self.device, self.mode = model, cfg, device, mode

    @torch.no_grad()
    def _encode(self, imgs: np.ndarray) -> torch.Tensor:
        return self.model.encode(obs_to_tensor(imgs, self.device))

    def make_cost_fn(self, task: MazeTask, pos, z_goal: torch.Tensor | None, goal_dist: np.ndarray | None):
        cfg = self.cfg
        weights = np.full(cfg.horizon, cfg.path_weight)
        weights[-1] = 1.0
        w = torch.as_tensor(weights, device=self.device, dtype=torch.float32)

        if self.mode == "latent":
            z0 = self._encode(task.obs(pos))

            @torch.no_grad()
            def cost(seqs):
                a = torch.as_tensor(seqs, device=self.device)
                zs = self.model.rollout(z0.expand(len(seqs), -1), a)  # (S,H,D)
                d = ((zs - z_goal) ** 2).sum(-1)
                return (d * w).sum(-1).cpu().numpy()

            return cost

        def cost(seqs):
            pts = _true_positions(task, pos, seqs)  # (S,H,2)
            if self.mode == "true_bfs":
                d = goal_dist[pts[..., 0], pts[..., 1]].astype(np.float64)
                return (d * weights).sum(-1)
            # true dynamics, latent cost: encode the true future observations
            imgs = np.stack([task.obs(tuple(p)) for p in pts.reshape(-1, 2)])
            with torch.no_grad():
                z = self._encode(imgs).view(len(seqs), cfg.horizon, -1)
                d = ((z - z_goal) ** 2).sum(-1)
                return (d * w).sum(-1).cpu().numpy()

        return cost

    def run_episode(self, task: MazeTask, rng: np.random.Generator) -> dict:
        """Receding-horizon execution in the true maze. Success = reaching the TRUE goal cell."""
        true_dist = bfs_distances(task.grid, task.goal)
        d0 = int(true_dist[task.start])
        max_steps = max(self.cfg.max_steps_factor * d0, self.cfg.horizon)
        # the planner aims at the goal it is shown: the (possibly moved) marker
        plan_dist = bfs_distances(task.grid, task.marker)
        z_goal = self._encode(task.goal_obs()) if self.mode != "true_bfs" else None
        pos, steps, first_cost, path = task.start, 0, None, [task.start]
        while steps < max_steps and pos != task.goal:
            seq, c = cem(self.make_cost_fn(task, pos, z_goal, plan_dist), self.cfg, rng)
            first_cost = c if first_cost is None else first_cost
            for a in seq[: self.cfg.replan_every]:
                pos = step(task.grid, pos, int(a))
                path.append(pos)
                steps += 1
                if pos == task.goal or steps >= max_steps:
                    break
        return {
            "success": bool(pos == task.goal),
            "steps": steps,
            "final_dist": int(true_dist[pos]),
            "plan_cost": float(first_cost if first_cost is not None else 0.0),
            "path": path,
        }


def attribute(model, cfg: PlannerConfig, device, task: MazeTask, seed: int) -> str:
    """Classify a failure of the latent planner by rerunning it with oracle components."""
    r1 = Planner(model, cfg, device, "true_latent").run_episode(task, np.random.default_rng(seed))
    if r1["success"]:
        return "model"
    r2 = Planner(model, cfg, device, "true_bfs").run_episode(task, np.random.default_rng(seed))
    if r2["success"]:
        return "cost"  # latent goal cost misleads even with perfect dynamics (e.g. stuck behind a wall)
    return "search_or_goal"  # fails even with true dynamics and BFS cost: horizon/search or moved goal
