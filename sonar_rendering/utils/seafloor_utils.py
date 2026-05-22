from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from sonar_rendering.core.geometry import _perlin_noise
from sonar_rendering.render.objects.polar_seafloor import PolarSeafloor


def world_to_local(pw, R, T):
    """pw is world point, R is a rotation matrix, and T is a translation matrix."""
    return (pw - T) @ R


def _to_tensor3(t, device, dtype):
    if not isinstance(t, torch.Tensor):
        t = torch.tensor(t, device=device, dtype=dtype)
    if t.numel() != 3:
        raise ValueError("Expected a 3D tuple/list.")
    return t


def _normalize(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def _plane_y_at_xz(
    n: torch.Tensor, p0: torch.Tensor, x: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """
    Solve n_x x + n_y y + n_z z = n · p0  for y (requires |n_y|>0).
    Shapes: x,z [...], n,p0 [3] -> y[...]
    """
    ny = n[1]
    if torch.abs(ny) < 1e-10:
        raise ValueError(
            "Plane normal has |n_y|≈0; cannot express as y(x,z) height-field."
        )
    c = torch.dot(n, p0)  # scalar
    return (c - n[0] * x - n[2] * z) / ny


def _grid_r_phi(
    min_range: float,
    max_range: float,
    n_range: int,
    beam_centers_rad: torch.Tensor,
    dtype,
    device,
):
    """
    Build a regular grid of slant ranges R and azimuth angles H.
    Returns: R[nr, naz], H[nr, naz], r_vals[nr]
    """
    if n_range < 1:
        raise ValueError("n_range must be >= 1")
    if n_range == 1:
        r_vals = torch.full((1,), float(min_range), device=device, dtype=dtype)
    else:
        r_vals = torch.linspace(
            min_range, max_range, n_range, device=device, dtype=dtype
        )
    H = beam_centers_rad[None, :]  # [1, naz]
    R = r_vals[:, None]  # [nr, 1]
    R = R.expand(-1, beam_centers_rad.numel())  # [nr, naz]
    H = H.expand_as(R)  # [nr, naz]
    return R, H, r_vals


def _xz_from_rho_h(rho: torch.Tensor, H: torch.Tensor):
    """
    Using your azimuth convention (matches your angles_to_dirs mapping at v=0):
      x =  sin(h) * rho
      z = -cos(h) * rho
    """
    x = torch.sin(H) * rho
    z = -torch.cos(H) * rho
    return x, z


def _shell_plane_intersection(
    n: torch.Tensor,
    p0: torch.Tensor,
    R: torch.Tensor,
    H: torch.Tensor,
    eps: float = 1e-10,
):
    """
    For each slant range R and azimuth H, find the point on the plane defined by
    (n, p0) that also lies on the sphere of radius R centered at the origin. The
    solution yields the planar radius rho and height y.

    Returns:
      rho:  [nr, naz]
      y:    [nr, naz]
      mask: [nr, naz] boolean indicating R large enough to intersect the plane
    """

    ny = n[1]
    if torch.abs(ny) < eps:
        raise ValueError(
            "Plane normal has |n_y|≈0; cannot express as y(x,z) height-field."
        )

    c = torch.dot(n, p0)  # signed distance from origin along n (n normalized)
    sin_h = torch.sin(H)
    cos_h = torch.cos(H)
    # Horizontal unit direction for azimuth H
    a = n[0] * sin_h + n[2] * (-cos_h)
    b = ny

    A = a * a + b * b
    A = torch.clamp(A, min=eps)
    B = -2.0 * a * c
    C = c * c - (b * b) * (R * R)

    disc = B * B - 4.0 * A * C
    mask = disc >= 0.0
    sqrt_disc = torch.sqrt(torch.clamp(disc, min=0.0))

    denom = 2.0 * A
    rho_pos = (-B + sqrt_disc) / denom
    rho_neg = (-B - sqrt_disc) / denom
    rho = torch.where(rho_pos >= 0.0, rho_pos, rho_neg)
    rho = torch.where(mask, rho, torch.zeros_like(rho))
    rho = torch.clamp(rho, min=0.0)

    y = torch.where(mask, (c - rho * a) / b, torch.zeros_like(rho))
    return rho, y, mask


def _atan2_safe(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # Just a shim; torch.atan2 already handles zeros well.
    return torch.atan2(y, x)


def create_flat_polar_seafloor(
    min_range: float,
    max_range: float,
    n_range: int,
    beam_centers: torch.Tensor,
    *,
    normal: Tuple[float, float, float] = (0.0, 1.0, 0.0),
    point: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    pad_front: int = 1,
    differentiable: bool = False,
    flat_reflectivity: bool = False,
    alpha: float = 500.0,
    trainable: bool = False,
    diffuse_exp=1.0,
    spec_kappa=0.2,
    spec_sigma_deg=5.0,
    color: Optional[Tuple[float, float, float]] = None,
) -> "PolarSeafloor":
    """Create a flat polar seafloor sampled on spherical shells.

    For each azimuth we intersect concentric spheres (slant ranges) with the
    target plane and convert the resulting height into an elevation angle.
    """
    dr = 0.0 if n_range == 1 else (max_range - min_range) / (n_range - 1)
    if n_range > 1:  # Pad front range
        min_range = min_range - dr * pad_front
        n_range += pad_front

    # angles in radians internally
    beam_centers_rad = torch.deg2rad(beam_centers)
    device, dtype = beam_centers_rad.device, beam_centers_rad.dtype

    n = _normalize(_to_tensor3(normal, device, dtype))
    p0 = _to_tensor3(point, device, dtype)

    # Polar grid (slant R, azimuth H)
    R, H, r_vals = _grid_r_phi(
        min_range, max_range, n_range, beam_centers_rad, dtype, device
    )
    rho, Y, mask = _shell_plane_intersection(n, p0, R, H)
    X, Z = _xz_from_rho_h(rho, H)

    rho_safe = torch.where(mask, rho, torch.ones_like(rho))
    Y_safe = torch.where(mask, Y, torch.zeros_like(Y))
    fallback_angle = -math.pi / 2.0 if n[1].item() >= 0.0 else math.pi / 2.0
    heights = torch.where(
        mask,
        _atan2_safe(Y_safe, rho_safe),
        torch.full_like(R, fallback_angle),
    )

    # Build kwargs and object
    kwargs = dict(
        reflectivity=None,
        beam_centers=beam_centers_rad,
        r_min=float(min_range),
        dr=float(dr),
        differentiable=differentiable,
        trainable=trainable,
        alpha=alpha,
        beta=15.0,
        big=10.0,
        diffuse_exp=float(diffuse_exp),
        spec_kappa=float(spec_kappa),
        spec_sigma_deg=float(spec_sigma_deg),
        flat_reflectivity=flat_reflectivity,
    )
    if color is not None:
        kwargs["color"] = color
    return PolarSeafloor(heights, **kwargs)


def create_perlin_polar_seafloor(
    min_range: float,
    max_range: float,
    n_range: int,
    beam_centers: torch.Tensor,
    *,
    scale: float = 1.0,
    res: Tuple[int, int] = (4, 4),
    normal: Tuple[float, float, float] = (0.0, 1.0, 0.0),
    point: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    pad_front: int = 1,
    differentiable: bool = False,
    flat_reflectivity: bool = False,
    alpha: float = 500.0,
    trainable: bool = False,
    diffuse_exp=1.0,
    spec_kappa=0.2,
    spec_sigma_deg=5.0,
    color: Optional[Tuple[float, float, float]] = None,
) -> "PolarSeafloor":
    """Create a polar seafloor with smooth Perlin variations on spherical shells.

    The base plane is sampled on concentric spheres and Perlin noise perturbs the
    height in +y before we convert the geometry into elevation angles.
    """
    dr = 0.0 if n_range == 1 else (max_range - min_range) / (n_range - 1)
    if n_range > 1:  # Pad front range
        min_range = min_range - dr * pad_front
        n_range += pad_front

    beam_centers_rad = torch.deg2rad(beam_centers)
    device, dtype = beam_centers_rad.device, beam_centers_rad.dtype

    n = _normalize(_to_tensor3(normal, device, dtype))
    p0 = _to_tensor3(point, device, dtype)

    # Polar grid (slant R, azimuth H) and plane intersection
    R, H, _ = _grid_r_phi(
        min_range, max_range, n_range, beam_centers_rad, dtype, device
    )
    rho, Y_plane, mask = _shell_plane_intersection(n, p0, R, H)
    X, Z = _xz_from_rho_h(rho, H)

    # Build a Cartesian lattice that spans the valid (x, z) footprint and sample
    # Perlin noise on it to avoid polar distortion.
    grid_nz = max(2, n_range)
    grid_nx = max(2, beam_centers_rad.numel())
    noise_grid = _perlin_noise((grid_nz, grid_nx), res).to(device=device, dtype=dtype)

    has_valid = bool(mask.any().item())
    if has_valid:
        x_valid = X[mask]
        z_valid = Z[mask]
        x_min, x_max = x_valid.min(), x_valid.max()
        z_min, z_max = z_valid.min(), z_valid.max()
        x_degenerate = bool(torch.isclose(x_max, x_min).item())
        z_degenerate = bool(torch.isclose(z_max, z_min).item())
    else:
        zero = torch.zeros((), device=device, dtype=dtype)
        x_min = x_max = zero
        z_min = z_max = zero
        x_degenerate = True
        z_degenerate = True

    if has_valid and not x_degenerate:
        u = (X - x_min) / (x_max - x_min)
    else:
        u = torch.zeros_like(X)

    if has_valid and not z_degenerate:
        v = (Z - z_min) / (z_max - z_min)
    else:
        v = torch.zeros_like(Z)

    sample_grid = torch.stack((u * 2.0 - 1.0, v * 2.0 - 1.0), dim=-1)
    sampled_noise = (
        F.grid_sample(
            noise_grid.unsqueeze(0).unsqueeze(0),
            sample_grid.unsqueeze(0),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        .squeeze(0)
        .squeeze(0)
    )

    scale_tensor = torch.as_tensor(scale, device=device, dtype=dtype)
    Y_total = torch.where(
        mask,
        Y_plane + scale_tensor * sampled_noise,
        Y_plane,
    )

    rho_safe = torch.where(mask, rho, torch.ones_like(rho))
    Y_safe = torch.where(mask, Y_total, torch.zeros_like(Y_total))
    fallback_angle = -math.pi / 2.0 if n[1].item() >= 0.0 else math.pi / 2.0
    heights = torch.where(
        mask,
        _atan2_safe(Y_safe, rho_safe),
        torch.full_like(R, fallback_angle),
    )

    kwargs = dict(
        reflectivity=None,
        beam_centers=beam_centers_rad,
        r_min=float(min_range),
        dr=float(dr),
        differentiable=differentiable,
        trainable=trainable,
        alpha=alpha,
        beta=15.0,
        big=10.0,
        diffuse_exp=float(diffuse_exp),
        spec_kappa=float(spec_kappa),
        spec_sigma_deg=float(spec_sigma_deg),
        flat_reflectivity=flat_reflectivity,
    )
    if color is not None:
        kwargs["color"] = color
    return PolarSeafloor(heights, **kwargs)


def get_max_plane(min_distance, max_distance, vertical_arclength, horizontal_arclength):
    """Finds the plane normal and point that maximally fills a renderer setup."""
    # angles (radians)
    el_min = math.radians(-0.5 * vertical_arclength)
    el_max = math.radians(+0.5 * vertical_arclength)
    r_min = float(min_distance)
    r_max = float(max_distance)
    h_min = math.radians(0.0)  # Minimum in absolute value
    h_max = math.radians(+0.5 * horizontal_arclength)

    x_max, y_max, z_max = (
        r_max * math.cos(el_max) * math.sin(h_min),
        r_max * math.sin(el_max),
        -r_max * math.cos(el_max) * math.cos(h_min),
    )
    x_min, y_min, z_min = (
        r_min * math.cos(el_min) * math.sin(h_max),
        r_min * math.sin(el_min),
        -r_min * math.cos(el_min) * math.cos(h_max),
    )

    p_max = torch.tensor([x_max, y_max, z_max], dtype=torch.float32)
    p_min = torch.tensor([x_min, y_min, z_min], dtype=torch.float32)

    d = p_max - p_min
    n = torch.tensor([0.0, d[2], -d[1]], dtype=torch.float32)

    # Plane equation: n·(x,y,z) = c
    c = torch.dot(n, p_min)
    # y-intercept: set x=0, z=0
    if abs(n[1].item()) < 1e-12:
        y_intercept = None  # either no intercept or undefined
    else:
        y_intercept = (c - n[2] * 0.0) / n[1]

    plane_normal = n / (n.norm() + 1e-12)
    plane_point = torch.tensor([0.0, y_intercept, 0.0], dtype=torch.float32)

    return plane_normal, plane_point


def algorithmic_height_fitting(
    renderer, train_seafloor, target_raw, vertical_arclength
):
    """Implements an algorithmic initialization of seafloor heights to fit a target."""
    if train_seafloor.heights.shape != target_raw.shape:
        raise ValueError(
            f"Shape mismatch: train_seafloor ({train_seafloor.heights.shape}) and "
            f"target_raw ({target_raw.shape}) must be the same shape."
        )
    start_heights = torch.full_like(
        train_seafloor.heights, np.deg2rad(-vertical_arclength / 1.95)
    )
    train_seafloor.heights.data = start_heights
    step_delta = renderer.vert_step_rad * 2
    start_intensity = renderer()[0, 1].item()
    train_seafloor.heights.add_(step_delta * 100)
    end_intensity = renderer()[0, 1].item()
    train_seafloor.heights.subtract_(step_delta * 100)

    intensity_delta = (end_intensity - start_intensity) / 100
    height_add = torch.cumsum(target_raw, dim=0) / intensity_delta * step_delta
    height_add_scaled = (height_add / height_add.max()) * np.deg2rad(
        vertical_arclength * 0.9
    )
    _ = train_seafloor.heights.add_(height_add_scaled)
