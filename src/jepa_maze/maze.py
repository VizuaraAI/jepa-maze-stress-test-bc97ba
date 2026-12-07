"""Grid mazes: generation, BFS, difficulty features, rendering and named observation shifts.

Grid convention: a 2D uint8 array, 1 = wall, 0 = free. Side length N is odd; cells live at odd
coordinates and are carved with randomized depth-first search, so every free cell is reachable.
Actions: 0 up, 1 down, 2 left, 3 right. Moving into a wall leaves the agent in place.
"""
from __future__ import annotations

import colorsys
from collections import deque
from dataclasses import dataclass

import numpy as np

ACTIONS = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)], dtype=np.int64)
INVERSE_ACTION = np.array([1, 0, 3, 2], dtype=np.int64)
N_ACTIONS = 4

WALL_RGB = (40, 44, 52)
FLOOR_RGB = (225, 228, 232)
AGENT_RGB = (220, 50, 47)
GOAL_RGB = (38, 139, 210)

SHIFT_KINDS = ("none", "colour", "wall", "goal")


@dataclass(frozen=True)
class Shift:
    """One named observation shift. kind in SHIFT_KINDS; magnitude meaning depends on kind:
    colour: hue rotation in degrees; wall: wall-thickness factor; goal: marker offset in cells."""

    kind: str = "none"
    magnitude: float = 0.0


NO_SHIFT = Shift()


def generate_maze(size: int, rng: np.random.Generator) -> np.ndarray:
    """Carve a perfect maze with iterative randomized DFS. size must be odd and >= 5."""
    assert size % 2 == 1 and size >= 5, "maze size must be odd and >= 5"
    grid = np.ones((size, size), dtype=np.uint8)
    start = (1, 1)
    grid[start] = 0
    stack = [start]
    while stack:
        r, c = stack[-1]
        nbrs = []
        for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            nr, nc = r + dr, c + dc
            if 0 < nr < size - 1 and 0 < nc < size - 1 and grid[nr, nc] == 1:
                nbrs.append((nr, nc))
        if not nbrs:
            stack.pop()
            continue
        nr, nc = nbrs[rng.integers(len(nbrs))]
        grid[(r + nr) // 2, (c + nc) // 2] = 0
        grid[nr, nc] = 0
        stack.append((nr, nc))
    return grid


def free_cells(grid: np.ndarray) -> np.ndarray:
    return np.argwhere(grid == 0)


def step(grid: np.ndarray, pos: tuple[int, int], action: int) -> tuple[int, int]:
    r, c = pos[0] + ACTIONS[action][0], pos[1] + ACTIONS[action][1]
    if grid[r, c] == 1:
        return (int(pos[0]), int(pos[1]))
    return (int(r), int(c))


def bfs_distances(grid: np.ndarray, source: tuple[int, int]) -> np.ndarray:
    """Shortest-path distance from source to every cell (-1 for walls/unreachable)."""
    dist = np.full(grid.shape, -1, dtype=np.int64)
    dist[source] = 0
    q = deque([source])
    while q:
        r, c = q.popleft()
        for dr, dc in ACTIONS:
            nr, nc = r + dr, c + dc
            if grid[nr, nc] == 0 and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                q.append((nr, nc))
    return dist


def count_dead_ends(grid: np.ndarray) -> int:
    """Free cells with exactly one free 4-neighbour."""
    free = grid == 0
    n = np.zeros_like(grid, dtype=np.int64)
    n[1:-1, 1:-1] = (
        free[:-2, 1:-1].astype(int) + free[2:, 1:-1] + free[1:-1, :-2] + free[1:-1, 2:]
    )
    return int(np.sum(free & (n == 1)))


def difficulty_features(grid: np.ndarray, start, goal) -> dict:
    """The three difficulty baselines agreed for the paper."""
    d = bfs_distances(grid, tuple(goal))[tuple(start)]
    return {"path_len": int(d), "dead_ends": count_dead_ends(grid), "maze_size": int(grid.shape[0])}


def _rotate_hue(rgb, degrees: float):
    h, s, v = colorsys.rgb_to_hsv(*(x / 255.0 for x in rgb))
    if s < 0.05:  # near-grey colours: give them saturation so the rotation is visible
        s = 0.45
    h = (h + degrees / 360.0) % 1.0
    return tuple(int(round(255 * x)) for x in colorsys.hsv_to_rgb(h, s, v))


def _shift_mask(mask: np.ndarray, dr: int, dc: int) -> np.ndarray:
    out = np.zeros_like(mask)
    h, w = mask.shape
    out[max(dr, 0): h + min(dr, 0), max(dc, 0): w + min(dc, 0)] = mask[
        max(-dr, 0): h + min(-dr, 0), max(-dc, 0): w + min(-dc, 0)
    ]
    return out


def _dilate(mask: np.ndarray, k: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(k):
        out = out | _shift_mask(out, 1, 0) | _shift_mask(out, -1, 0) | _shift_mask(out, 0, 1) | _shift_mask(out, 0, -1)
    return out


def _erode(mask: np.ndarray, k: int) -> np.ndarray:
    return ~_dilate(~mask, k)


def goal_marker_cell(grid: np.ndarray, goal, shift: Shift, rng: np.random.Generator | None = None):
    """Where the goal marker is drawn. Under the 'goal' shift it is moved to a free cell at the
    requested BFS offset from the true goal (the task's true goal does not move)."""
    if shift.kind != "goal" or shift.magnitude <= 0:
        return tuple(int(x) for x in goal)
    dist = bfs_distances(grid, tuple(goal))
    cands = np.argwhere(dist == int(shift.magnitude))
    if len(cands) == 0:
        return tuple(int(x) for x in goal)
    idx = 0 if rng is None else int(rng.integers(len(cands)))
    return tuple(int(x) for x in cands[idx])


def render(
    grid: np.ndarray,
    agent,
    marker,
    shift: Shift = NO_SHIFT,
    img_size: int = 64,
    cell_px: int = 8,
) -> np.ndarray:
    """Render a top-down RGB uint8 image (img_size, img_size, 3).

    marker is the cell where the goal marker is drawn (already includes any 'goal' shift).
    'colour' and 'wall' shifts are applied here."""
    n = grid.shape[0]
    wall = np.kron(grid.astype(bool), np.ones((cell_px, cell_px), dtype=bool))
    if shift.kind == "wall" and shift.magnitude != 1.0:
        # grow/shrink each wall side by a quarter of a cell per unit of |factor - 1|; corridors stay open
        k = max(1, int(round(abs(shift.magnitude - 1.0) * cell_px / 4)))
        wall = _dilate(wall, k) if shift.magnitude > 1.0 else _erode(wall, k)
    wall_rgb, floor_rgb = WALL_RGB, FLOOR_RGB
    if shift.kind == "colour" and shift.magnitude != 0:
        wall_rgb = _rotate_hue(WALL_RGB, shift.magnitude)
        floor_rgb = _rotate_hue(FLOOR_RGB, shift.magnitude)
    hi = np.empty(wall.shape + (3,), dtype=np.uint8)
    hi[:] = floor_rgb
    hi[wall] = wall_rgb
    pad = max(1, cell_px // 4)
    for cell, rgb in ((marker, GOAL_RGB), (agent, AGENT_RGB)):
        r, c = int(cell[0]) * cell_px, int(cell[1]) * cell_px
        hi[r + pad: r + cell_px - pad, c + pad: c + cell_px - pad] = rgb
    idx = (np.arange(img_size) * (n * cell_px) / img_size).astype(np.int64)
    return hi[idx][:, idx]


@dataclass
class MazeTask:
    """A single planning task: layout, start, true goal, and the shift applied to observations."""

    grid: np.ndarray
    start: tuple[int, int]
    goal: tuple[int, int]
    shift: Shift = NO_SHIFT
    marker: tuple[int, int] | None = None
    img_size: int = 64
    cell_px: int = 8

    def __post_init__(self):
        if self.marker is None:
            self.marker = goal_marker_cell(self.grid, self.goal, self.shift)

    def obs(self, pos) -> np.ndarray:
        return render(self.grid, pos, self.marker, self.shift, self.img_size, self.cell_px)

    def goal_obs(self) -> np.ndarray:
        """The goal image the planner receives: agent standing on the (possibly moved) marker."""
        return self.obs(self.marker)
