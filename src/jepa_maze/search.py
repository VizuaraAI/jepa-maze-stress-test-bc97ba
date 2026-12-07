"""Task distributions, random vs adaptive failure search, and rarity scores.

Search space x = (layout seed, size, shift option, start/goal distance bin, start, goal).
p0 (natural task distribution): size uniform, shift = none with prob p_no_shift (rest split evenly
over shift kinds, then magnitudes), start/goal uniform over ordered pairs of distinct free cells.

The adaptive proposal q is a factorized categorical over (size, shift option, distance bin),
refit to failures with the cross-entropy method. A floor on every probability keeps the
proposal from starving regions it has not yet seen fail. Importance weights w = p0(x)/q(x)
give unbiased failure-probability (rarity) estimates under p0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .maze import Shift, bfs_distances, free_cells, generate_maze

N_BINS = 3


def shift_options(shift_cfg: dict) -> list[Shift]:
    opts = [Shift("none", 0.0)]
    for kind in ("colour", "wall", "goal"):
        opts += [Shift(kind, float(m)) for m in shift_cfg.get(kind, [])]
    return opts


def p0_shift(options: list[Shift], p_no_shift: float) -> np.ndarray:
    kinds = sorted({o.kind for o in options if o.kind != "none"})
    p = np.zeros(len(options))
    for i, o in enumerate(options):
        if o.kind == "none":
            p[i] = p_no_shift
        else:
            n_mag = sum(1 for x in options if x.kind == o.kind)
            p[i] = (1 - p_no_shift) / len(kinds) / n_mag
    return p / p.sum()


def all_pairs(grid: np.ndarray):
    """Ordered pairs of distinct free cells with their BFS distance and distance bin."""
    cells = [tuple(c) for c in free_cells(grid)]
    starts, goals, dists = [], [], []
    for g in cells:
        d = bfs_distances(grid, g)
        for s in cells:
            if s != g:
                starts.append(s)
                goals.append(g)
                dists.append(d[s])
    dists = np.array(dists)
    bins = np.minimum((N_BINS * dists / dists.max()).astype(int), N_BINS - 1)
    return starts, goals, dists, bins


@dataclass
class Proposal:
    sizes: list
    options: list
    q_size: np.ndarray
    q_shift: np.ndarray
    q_bin: np.ndarray | None  # None means "uniform over pairs", i.e. the natural distribution
    p_size: np.ndarray = field(default=None)
    p_shift: np.ndarray = field(default=None)

    @classmethod
    def natural(cls, sizes, options, p_no_shift):
        ps, psh = np.full(len(sizes), 1 / len(sizes)), p0_shift(options, p_no_shift)
        return cls(sizes, options, ps.copy(), psh.copy(), None, ps, psh)

    @classmethod
    def balanced(cls, sizes, options, p_no_shift):
        """Evaluation set: every shift option equally often (weights still refer to p0)."""
        prop = cls.natural(sizes, options, p_no_shift)
        prop.q_shift = np.full(len(options), 1 / len(options))
        return prop

    def sample(self, rng: np.random.Generator) -> dict:
        while True:
            si = int(rng.choice(len(self.sizes), p=self.q_size))
            hi = int(rng.choice(len(self.options), p=self.q_shift))
            layout_seed = int(rng.integers(2**31 - 1))
            grid = generate_maze(int(self.sizes[si]), np.random.default_rng(layout_seed))
            starts, goals, dists, bins = all_pairs(grid)
            n_pairs = len(starts)
            if self.q_bin is None:
                j = int(rng.integers(n_pairs))
                w_pair = 1.0
            else:
                b = int(rng.choice(N_BINS, p=self.q_bin))
                members = np.flatnonzero(bins == b)
                if len(members) == 0:
                    continue
                j = int(rng.choice(members))
                w_pair = (len(members) / n_pairs) / self.q_bin[b]
            w = (self.p_size[si] / self.q_size[si]) * (self.p_shift[hi] / self.q_shift[hi]) * w_pair
            return {
                "grid": grid, "layout_seed": layout_seed, "size_idx": si, "shift_idx": hi,
                "shift": self.options[hi], "start": starts[j], "goal": goals[j],
                "dist_bin": int(bins[j]), "weight": float(w),
            }

    def ce_update(self, records: list[dict], alpha: float, floor: float) -> None:
        """Move q toward the importance-weighted distribution of failures."""
        fails = [r for r in records if not r["success"]]
        if not fails:
            return
        w = np.array([r["weight"] for r in fails])

        def refit(q, key, n):
            freq = np.zeros(n)
            for r, wi in zip(fails, w):
                freq[r[key]] += wi
            freq /= freq.sum()
            q = (1 - alpha) * q + alpha * freq
            q = np.maximum(q, floor)
            return q / q.sum()

        self.q_size = refit(self.q_size, "size_idx", len(self.sizes))
        self.q_shift = refit(self.q_shift, "shift_idx", len(self.options))
        q_bin = self.q_bin if self.q_bin is not None else np.full(N_BINS, 1 / N_BINS)
        self.q_bin = refit(q_bin, "dist_bin", N_BINS)


def failure_type(r: dict) -> str:
    return f"{r['shift_kind']}:{r['shift_mag']:g}|N={r['maze_size']}|bin={r['dist_bin']}|{r.get('attribution', 'na')}"


def rarity_table(records: list[dict], n_boot: int = 500, seed: int = 0) -> list[dict]:
    """Importance-weighted probability of each failure type under p0, with bootstrap 95% CIs.
    Rarity score = -log10(p_hat). Sorted rarest first."""
    rng = np.random.default_rng(seed)
    n = len(records)
    types = np.array([failure_type(r) if not r["success"] else "" for r in records])
    w = np.array([r["weight"] for r in records])
    rows = []
    for k in sorted(set(types) - {""}):
        contrib = w * (types == k)
        p_hat = contrib.sum() / n
        boots = [contrib[rng.integers(0, n, n)].sum() / n for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({
            "type": k, "count": int((types == k).sum()), "p_hat": float(p_hat),
            "rarity": float(-np.log10(max(p_hat, 1e-12))), "p_lo": float(lo), "p_hi": float(hi),
        })
    return sorted(rows, key=lambda r: -r["rarity"])
