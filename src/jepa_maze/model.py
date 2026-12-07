"""A small LeWorldModel-style JEPA: CNN encoder, action-conditioned MLP predictor, and the
SIGReg Gaussian regularizer. Two loss terms, one hyperparameter, no EMA, no stop-gradient,
no pixel reconstruction (Maes et al., 2026; Balestriero and LeCun, 2025)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .maze import N_ACTIONS


class Encoder(nn.Module):
    def __init__(self, latent_dim: int = 64, img_size: int = 64):
        super().__init__()
        chans = [3, 32, 64, 128, 128]
        layers = []
        for cin, cout in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(cin, cout, 4, stride=2, padding=1), nn.GroupNorm(8, cout), nn.GELU()]
        self.conv = nn.Sequential(*layers)
        feat = 128 * (img_size // 16) ** 2
        self.head = nn.Linear(feat, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x).flatten(1))


class Predictor(nn.Module):
    """z_{t+1} = z_t + MLP([z_t, onehot(a_t)])."""

    def __init__(self, latent_dim: int = 64, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + N_ACTIONS, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        a1h = F.one_hot(a.long(), N_ACTIONS).to(z.dtype)
        return z + self.net(torch.cat([z, a1h], dim=-1))


def sigreg(z: torch.Tensor, n_proj: int = 256, n_points: int = 17, t_max: float = 3.0) -> torch.Tensor:
    """Sketched isotropic Gaussian regularizer (Epps-Pulley style).

    Projects embeddings on random unit directions and penalizes the weighted squared distance
    between the empirical characteristic function of each 1D projection and that of N(0, 1)."""
    b, d = z.shape
    dirs = torch.randn(d, n_proj, device=z.device, dtype=z.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True)
    proj = z @ dirs  # (B, M)
    t = torch.linspace(-t_max, t_max, n_points, device=z.device, dtype=z.dtype)
    xt = proj.unsqueeze(-1) * t  # (B, M, T)
    target = torch.exp(-0.5 * t**2)
    err = (torch.cos(xt).mean(0) - target) ** 2 + torch.sin(xt).mean(0) ** 2  # (M, T)
    stat = torch.trapezoid(err * target, t, dim=-1)  # (M,)
    return stat.mean() * b


class JEPAWorldModel(nn.Module):
    def __init__(self, latent_dim: int = 64, hidden: int = 512, img_size: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim, img_size)
        self.predictor = Predictor(latent_dim, hidden)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """z0 (B,D), actions (B,H) -> predicted latents (B,H,D) for steps 1..H."""
        zs, z = [], z0
        for k in range(actions.shape[1]):
            z = self.predictor(z, actions[:, k])
            zs.append(z)
        return torch.stack(zs, dim=1)

    def loss(self, obs: torch.Tensor, actions: torch.Tensor, sigreg_weight: float, n_proj: int):
        """obs (B,L+1,3,H,W) float, actions (B,L). Multi-step latent prediction + SIGReg."""
        b, l1 = obs.shape[:2]
        z = self.encode(obs.flatten(0, 1)).view(b, l1, -1)
        z_hat = self.rollout(z[:, 0], actions)
        pred = F.mse_loss(z_hat, z[:, 1:])
        reg = sigreg(z.flatten(0, 1), n_proj=n_proj)
        return pred + sigreg_weight * reg, {"pred": pred.item(), "sigreg": reg.item()}
