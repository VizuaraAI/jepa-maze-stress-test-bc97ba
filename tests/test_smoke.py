"""Fast checks that run in seconds on CPU: `pytest -q`."""
import numpy as np
import torch

from jepa_maze.gate import warmup_history
from jepa_maze.maze import MazeTask, Shift, bfs_distances, count_dead_ends, free_cells, generate_maze, step
from jepa_maze.model import JEPAWorldModel, sigreg
from jepa_maze.planner import Planner, PlannerConfig
from jepa_maze.search import Proposal, shift_options


def test_maze_is_connected():
    g = generate_maze(13, np.random.default_rng(0))
    cells = free_cells(g)
    d = bfs_distances(g, tuple(cells[0]))
    assert (d[g == 0] >= 0).all()
    assert count_dead_ends(g) > 0


def test_shifts_keep_corridors_open():
    g = generate_maze(13, np.random.default_rng(0))
    s = tuple(free_cells(g)[0])
    base = MazeTask(g, s, s).obs(s)
    for sh in (Shift("colour", 90), Shift("wall", 2.0), Shift("wall", 0.5)):
        img = MazeTask(g, s, s, sh).obs(s)
        assert img.shape == (64, 64, 3) and not np.array_equal(img, base)
        assert len(np.unique(img.reshape(-1, 3), axis=0)) >= 3  # walls, floor and markers all visible


def test_warmup_ends_at_start():
    g = generate_maze(9, np.random.default_rng(1))
    cells = free_cells(g)
    task = MazeTask(g, tuple(cells[3]), tuple(cells[-1]))
    pos, acts = warmup_history(task, 4, np.random.default_rng(0))
    assert pos[-1] == task.start
    for p, a, q in zip(pos[:-1], acts, pos[1:]):
        assert step(g, p, a) == q


def test_model_loss_and_sigreg():
    m = JEPAWorldModel(latent_dim=16, hidden=32)
    obs = torch.randn(4, 3, 3, 64, 64)
    loss, parts = m.loss(obs, torch.randint(0, 4, (4, 2)), 0.1, 16)
    loss.backward()
    assert torch.isfinite(loss) and set(parts) == {"pred", "sigreg"}
    assert sigreg(torch.randn(512, 8)) < sigreg(torch.randn(512, 8) * 5 + 3)


def test_oracle_planner_solves_maze():
    g = generate_maze(9, np.random.default_rng(2))
    cells = free_cells(g)
    task = MazeTask(g, tuple(cells[0]), tuple(cells[-1]))
    cfg = PlannerConfig(horizon=12, samples=128, elites=16, iters=4)
    res = Planner(None, cfg, "cpu", "true_bfs").run_episode(task, np.random.default_rng(0))
    assert res["success"]


def test_natural_proposal_has_unit_weights():
    prop = Proposal.natural([9], shift_options({"colour": [90]}), 0.7)
    assert prop.sample(np.random.default_rng(0))["weight"] == 1.0
