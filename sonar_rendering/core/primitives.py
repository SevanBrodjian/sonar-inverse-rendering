from __future__ import annotations

import torch


def plane_intersect(
    ro: torch.Tensor,
    rd: torch.Tensor,
    normal: torch.Tensor,
    point: torch.Tensor,
) -> torch.Tensor:
    denom = (normal * rd).sum(dim=-1)
    eps = 1e-6
    parallel = denom.abs() < eps

    numer = ((point - ro) * normal).sum(dim=-1)
    t_raw = numer / denom

    valid = (~parallel) & (t_raw > 0.0)
    fallback = torch.full_like(t_raw, float("inf"))
    return torch.where(valid, t_raw, fallback)


def plane_intersect_diff(
    ro: torch.Tensor,
    rd: torch.Tensor,
    normal: torch.Tensor,
    point: float,
    alpha: float,
    beta: float,
    big: float,
) -> torch.Tensor:
    denom = torch.sum(normal * rd, dim=-1)
    eps = 1e-6
    inv_denom = denom / (denom * denom + eps)

    numer = torch.sum((point - ro) * normal, dim=-1)
    t_raw = numer * inv_denom

    # Approximate hit mask with sharp sigmoids
    w_parallel = torch.sigmoid(alpha * (denom.abs() - 1e-6))  # ≈0 when ∥
    w_front = torch.sigmoid(alpha * t_raw)  # ≈0 when t<0
    w_hit = w_parallel * w_front  # in (0,1)

    # Approximate min(t_raw, big) with soft-min
    big_t = torch.full_like(t_raw, big)
    t_softmin = -(1 / beta) * torch.logsumexp(
        torch.stack([-beta * t_raw, -beta * big_t], dim=-1), dim=-1
    )
    t_smooth = w_hit * t_softmin + (1 - w_hit) * big

    return t_smooth


def sphere_intersect(
    ro: torch.Tensor,
    rd: torch.Tensor,
    center: torch.Tensor,
    radius: float,
) -> torch.Tensor:
    oc = ro - center
    b = (oc * rd).sum(dim=-1)  # dot(oc, rd)
    c = (oc * oc).sum(dim=-1) - radius * radius  # ‖oc‖² - r²
    disc = b * b - c

    hit = disc > 0
    sqrt_d = torch.sqrt(disc.clamp(min=0.0))
    t_raw = -b - sqrt_d

    valid = hit & (t_raw > 0.0)
    fallback = torch.full_like(t_raw, float("inf"))

    return torch.where(valid, t_raw, fallback)


def sphere_intersect_diff(
    ro: torch.Tensor,
    rd: torch.Tensor,
    center: torch.Tensor,
    radius: float,
    alpha: float,
    beta: float,
    big: float,
) -> torch.Tensor:
    oc = ro - center
    b = (oc * rd).sum(-1)
    c = (oc * oc).sum(-1) - radius**2
    disc = b * b - c

    disc_pos = torch.relu(disc)
    sqrt_d = torch.sqrt(disc_pos + 1e-6)
    t_raw = -b - sqrt_d

    # Approximate hit mask with sharp sigmoids
    w_disc = torch.sigmoid(alpha * disc)
    w_t = torch.sigmoid(alpha * t_raw)
    w_hit = w_disc * w_t

    # Approximate min(t_raw, big) with soft-min
    big_t = torch.full_like(t_raw, big)
    t_min = -(1 / beta) * torch.logsumexp(
        torch.stack([-beta * t_raw, -beta * big_t], dim=-1), dim=-1
    )
    t_smooth = w_hit * t_min + (1 - w_hit) * big

    return t_smooth
