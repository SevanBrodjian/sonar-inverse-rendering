from __future__ import annotations

import math
from typing import Tuple

import torch


def _safe_norm(v: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    return torch.sqrt(torch.clamp(torch.sum(v * v, dim=-1, keepdim=True), min=eps))


def _gaussian_bins_weights(t, n_bins, t0, t1, sigma_bins: float):
    """Return Gaussian weights for every bin.

    Parameters
    ----------
    t : torch.Tensor
        Hit times.
    n_bins : int
        Number of range bins.
    t0, t1 : float
        Min and max times defining the binning range.
    sigma_bins : float
        Standard deviation of the Gaussian in units of bins.

    Returns
    -------
    torch.Tensor
        Weights of shape ``t.shape + (n_bins,)`` normalised to sum to 1 for
        each hit time.
    """

    u = (t - t0) / (t1 - t0) * (n_bins - 1)  # fractional bin coord
    bins = torch.arange(n_bins, device=t.device, dtype=t.dtype)
    diff = u.unsqueeze(-1) - bins  # [..., n_bins]
    weights = torch.exp(-0.5 * (diff / sigma_bins) ** 2)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)
    return weights


def _perlin_noise(shape: Tuple[int, int], res: Tuple[int, int]) -> torch.Tensor:
    """Generate 2D Perlin noise."""

    ny, nx = shape  # rows (z), cols (x)
    ry, rx = res
    angles = 2 * math.pi * torch.rand(ry + 1, rx + 1)
    gradients = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)

    x = torch.arange(nx, dtype=torch.float32) / nx * rx
    y = torch.arange(ny, dtype=torch.float32) / ny * ry
    gx, gy = torch.meshgrid(x, y, indexing="ij")
    x0 = gx.floor().long()
    y0 = gy.floor().long()
    xf = gx - x0.float()
    yf = gy - y0.float()

    def fade(t: torch.Tensor) -> torch.Tensor:
        return t * t * t * (t * (t * 6 - 15) + 10)

    g00 = gradients[y0, x0]
    g10 = gradients[y0, x0 + 1]
    g01 = gradients[y0 + 1, x0]
    g11 = gradients[y0 + 1, x0 + 1]

    def dot(g, dx, dy):
        return g[..., 0] * dx + g[..., 1] * dy

    n00 = dot(g00, xf, yf)
    n10 = dot(g10, xf - 1, yf)
    n01 = dot(g01, xf, yf - 1)
    n11 = dot(g11, xf - 1, yf - 1)

    u = fade(xf)
    v = fade(yf)

    nx0 = n00 * (1 - u) + n10 * u
    nx1 = n01 * (1 - u) + n11 * u
    n = nx0 * (1 - v) + nx1 * v
    return n.permute(1, 0)
