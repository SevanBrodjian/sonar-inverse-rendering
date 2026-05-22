# polar_seafloor_helpers.py
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def _nearest_az_indices(
    rd_az: torch.Tensor, beam_centers: torch.Tensor
) -> torch.Tensor:
    """
    Map each ray azimuth to the nearest beam center.
    rd_az: [n_az, n_el] (radians)
    beam_centers: [naz] (radians, monotonically increasing preferred)
    returns: idx [n_az, n_el] with values in [0, naz-1]
    """
    # Broadcasting abs diff: [n_az, n_el, naz]
    # If your grids get huge, consider precomputing an integer map
    # or using bucketize for monotone centers.
    diffs = torch.abs(rd_az[..., None] - beam_centers[None, None, :])
    idx = diffs.argmin(dim=-1)
    return idx


def _gather_cols(mat: torch.Tensor, col_idx: torch.Tensor) -> torch.Tensor:
    """
    Gather columns from a [nr, naz] matrix using per-ray col indices [n_az, n_el].
    Returns: [nr, n_az, n_el]
    """
    nr, naz = mat.shape
    flat = mat[:, col_idx.reshape(-1)]  # [nr, n_az*n_el]
    return flat.view(nr, *col_idx.shape)  # [nr, n_az, n_el]


def _compute_polar_normals(
    theta: torch.Tensor,  # [nr, n_az] angular elevation θ(s,φ) in radians
    rd_az_list: torch.Tensor,  # [n_az] azimuths φ (radians) from theta's columns
    r_vals: torch.Tensor,  # [nr] slant ranges s for each row
) -> torch.Tensor:
    """
    Compute world-space unit normals n(s,φ) from a polar heightmap θ(s,φ).
    Convention matches k(H,V): x=cosV*sinH, y=sinV, z=-cosH*cosV.

    p(s,φ) = s * u(θ,φ), where u = [cosθ*sinφ, sinθ, -cosθ*cosφ]
    n ∝ (∂p/∂s) × (∂p/∂φ), then normalized and oriented to face the sensor.

    Returns:
      n: [nr, n_az, 3]
    """
    nr, naz = theta.shape
    device, dtype = theta.device, theta.dtype

    # finite differences in s and φ (central, with edge one-sided)
    # dθ/ds
    dtheta_ds = torch.empty_like(theta)
    # interior
    dtheta_ds[1:-1] = (theta[2:] - theta[:-2]) / (r_vals[2:, None] - r_vals[:-2, None])
    # edges
    dtheta_ds[0] = (theta[1] - theta[0]) / (r_vals[1] - r_vals[0])
    dtheta_ds[-1] = (theta[-1] - theta[-2]) / (r_vals[-1] - r_vals[-2])

    # dθ/dφ
    dphi = torch.empty(naz, device=device, dtype=dtype)
    dphi[1:-1] = (rd_az_list[2:] - rd_az_list[:-2]) / 2
    dphi[0] = (rd_az_list[1] - rd_az_list[0]).clamp_min(1e-12)
    dphi[-1] = (rd_az_list[-1] - rd_az_list[-2]).clamp_min(1e-12)

    dtheta_dphi = torch.empty_like(theta)
    # central for interior az
    dtheta_dphi[:, 1:-1] = (theta[:, 2:] - theta[:, :-2]) / (
        rd_az_list[2:] - rd_az_list[:-2]
    ).clamp_min(1e-12)
    # one-sided at edges
    dtheta_dphi[:, 0] = (theta[:, 1] - theta[:, 0]) / dphi[0]
    dtheta_dphi[:, -1] = (theta[:, -1] - theta[:, -2]) / dphi[-1]

    # Build u, du/dθ, du/ dφ on grid
    # Broadcast θ(s,φ) and φ to [nr, naz]
    phi = rd_az_list[None, :].expand(nr, naz)
    th = theta

    cos_th, sin_th = torch.cos(th), torch.sin(th)
    cos_ph, sin_ph = torch.cos(phi), torch.sin(phi)

    # u = [cosθ*sinφ, sinθ, -cosθ*cosφ]
    ux = cos_th * sin_ph
    uy = sin_th
    uz = -cos_th * cos_ph

    # du/dθ = [-sinθ*sinφ, cosθ, sinθ*cosφ]
    du_dth_x = -sin_th * sin_ph
    du_dth_y = cos_th
    du_dth_z = sin_th * cos_ph

    # du/dφ = [cosθ*cosφ, 0, cosθ*sinφ]
    du_dph_x = cos_th * cos_ph
    du_dph_y = torch.zeros_like(du_dph_x)
    du_dph_z = cos_th * sin_ph

    s = r_vals[:, None]  # [nr,1]

    # ∂p/∂s = u + s * (dθ/ds) * du/dθ
    dps_x = ux + s * dtheta_ds * du_dth_x
    dps_y = uy + s * dtheta_ds * du_dth_y
    dps_z = uz + s * dtheta_ds * du_dth_z

    # ∂p/∂φ = s * (du/dφ + (dθ/dφ) * du/dθ)
    dpp_x = s * (du_dph_x + dtheta_dphi * du_dth_x)
    dpp_y = s * (du_dph_y + dtheta_dphi * du_dth_y)
    dpp_z = s * (du_dph_z + dtheta_dphi * du_dth_z)

    # n = dps × dpp
    nx = dps_y * dpp_z - dps_z * dpp_y
    ny = dps_z * dpp_x - dps_x * dpp_z
    nz = dps_x * dpp_y - dps_y * dpp_x
    n = torch.stack([nx, ny, nz], dim=-1)  # [nr, naz, 3]

    # Face the sensor at the origin: if n • (-u) < 0, flip n
    # (-u) points toward the origin; u depends on θ,φ
    u = torch.stack([ux, uy, uz], dim=-1)
    face = (n * (-u)).sum(dim=-1, keepdim=True)  # [nr, naz, 1]
    n = torch.where(face >= 0, n, -n)

    # Normalize
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return n  # [nr, naz, 3]


def _ray_dir_from_polar(H: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Match Scene._angles_to_dirs convention:
      x = cos(V) * sin(H)
      y = sin(V)
      z = -cos(H) * cos(V)
    Inputs:
      H, V: broadcastable to same shape
    Returns:
      k: [..., 3] unit vectors from sensor -> surface
    """
    x = torch.cos(V) * torch.sin(H)
    y = torch.sin(V)
    z = -torch.cos(H) * torch.cos(V)
    k = torch.stack((x, y, z), dim=-1)
    return k / k.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def prepare_columns(
    heights: torch.Tensor,  # [nr, naz]
    reflect: torch.Tensor,  # [nr, naz]
    beam_centers: torch.Tensor,  # [naz]
    rd_rad: torch.Tensor,  # [n_az, n_el, 2] (az, el)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
      heights_cols: [nr, n_az, n_el]
      reflect_cols: [nr, n_az, n_el]
      el: [n_az, n_el]
      az_idx: [n_az, n_el] (for diagnostics)
    """
    rd_az = rd_rad[..., 0]  # [n_az, n_el]
    rd_el = rd_rad[..., 1]  # [n_az, n_el]
    az_idx = _nearest_az_indices(rd_az, beam_centers)
    heights_cols = _gather_cols(heights, az_idx)  # [nr, n_az, n_el]
    reflect_cols = _gather_cols(reflect, az_idx)  # [nr, n_az, n_el]
    return heights_cols, reflect_cols, rd_el, beam_centers[az_idx]


def first_hit_hard(
    heights_cols: torch.Tensor,  # [nr, n_az, n_el] angular elevation at each (r, az)
    rd_el: torch.Tensor,  # [n_az, n_el] ray elevation (radians)
    r_vals: torch.Tensor,  # [nr] slant ranges
    reflect_cols: torch.Tensor,  # [nr, n_az, n_el] reflection at each (r, az)
    rd_az_beam: torch.Tensor,  # [n_az, n_el] azimuth per ray (beam centers)
    *,
    diffuse_exp: float = 1.0,
    spec_kappa: float = 0.2,
    spec_sigma_deg: float = 5.0,
    apply_jacobian: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Discrete first index j where heights >= rd_el. If none, t=+inf, refl=0.
    Returns r: [n_az, n_el], refl: [n_az, n_el]
    """
    nr, n_az, n_el = heights_cols.shape
    # Compare per bin
    hit_mask = heights_cols >= rd_el.unsqueeze(0)  # [nr, n_az, n_el]
    hit_any = hit_mask.any(dim=0)  # [n_az, n_el]
    # First index: argmax on boolean gives first True (but 0 if none True)
    first_idx = hit_mask.float().argmax(
        dim=0
    )  # [n_az, n_el], entries are ints in [0, nr)

    # Range at first hit
    r_flat = r_vals[first_idx.reshape(-1)]  # [n_az*n_el]
    r = r_flat.view_as(first_idx)  # [n_az, n_el]
    # If no hit, set +inf
    r = torch.where(hit_any, r, torch.full_like(r, float("inf")))

    # Prepare normals per (s, az) using the el=0 slice (columns identical across el)
    theta_sa = heights_cols[:, :, 0]  # [nr, n_az]
    # azimuth list per column:
    rd_az_list = rd_az_beam[:, 0]  # [n_az]
    n_sa = _compute_polar_normals(theta_sa, rd_az_list, r_vals)  # [nr, n_az, 3]

    # Build ray directions k(H,V)
    k = _ray_dir_from_polar(rd_az_beam, rd_el)  # [n_az, n_el, 3]

    # Gather normal and rho_d at the first-hit index
    az_grid = (
        torch.arange(n_az, device=first_idx.device).unsqueeze(1).expand_as(first_idx)
    )
    n_hit = n_sa[first_idx.long(), az_grid, :]  # [n_az, n_el, 3]
    rho_d_hit = torch.gather(reflect_cols, dim=0, index=first_idx.unsqueeze(0)).squeeze(
        0
    )  # [n_az, n_el]

    # Backscatter at the hit
    sigma_psi = float(spec_sigma_deg) * (3.141592653589793 / 180.0)
    # _bs_diff_spec expects [n_az, 3] per bin, but here each ray can hit a different j.
    # Compute per-ray BS directly:
    n = n_hit
    mu = (-k * n).sum(dim=-1).clamp(min=0.0)  # [n_az, n_el]
    nk = (n * k).sum(dim=-1, keepdim=True)
    rdir = k - 2.0 * nk * n
    cos_psi = (rdir * (-k)).sum(dim=-1).clamp(-1.0, 1.0)
    psi2 = torch.arccos(cos_psi) ** 2
    bs = rho_d_hit * (mu**diffuse_exp) + (spec_kappa * rho_d_hit) * torch.exp(
        -psi2 / (2.0 * (sigma_psi**2))
    )

    if apply_jacobian:
        r_clamped = r.clamp_min(1e-3)  # [n_az, n_el]
        mu_clamped = mu.clamp_min(1e-6)  # [n_az, n_el]
        bs = bs * (r_clamped**2 / mu_clamped)

    bs = torch.where(hit_any, bs, torch.zeros_like(bs))
    return r, bs


def first_hit_soft(
    heights_cols: torch.Tensor,  # [nr, n_az, n_el], angular elevation per bin
    rd_el: torch.Tensor,  # [n_az, n_el], ray elevation (radians)
    r_vals: torch.Tensor,  # [nr], **slant** ranges for each bin j
    reflect_cols: torch.Tensor,  # [nr, n_az, n_el]
    rd_az_beam: torch.Tensor,
    *,
    alpha: float = 500.0,  # start modest; anneal up during training
    r_overflow: float = None,  # fallback range if no hit; default = r_vals.max() * 1.05
    diffuse_exp: float = 1.0,
    spec_kappa: float = 0.2,
    spec_sigma_deg: float = 5.0,
    apply_jacobian: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Differentiable 'first exceedance' via hazard weights in log-space.
      logits_j = alpha * (heights_j - rd_el)
      p_j      = sigmoid(logits_j)
      w_j      = p_j * Π_{i<j} (1 - p_i)

    We add an overflow bin with weight w_inf = Π_i (1 - p_i), r = r_overflow, refl = 0.
    This keeps sum of weights = 1 and preserves gradients even when no-hit is likely.
    Returns:
      r_exp   : [n_az, n_el] (expected slant range of first hit; finite)
      refl_exp: [n_az, n_el] (expected reflectivity at first hit;
         0 if overflow dominates)
    """
    nr, n_az, n_el = heights_cols.shape
    device = heights_cols.device
    dtype = heights_cols.dtype

    if r_overflow is None:
        r_overflow = r_vals[-1].item() * 1.05

    # Positive values are a hit, negative is a miss
    logits = alpha * (heights_cols - rd_el.unsqueeze(0))  # [nr, n_az, n_el]

    # Log-probabilities for stability:
    log_p = F.logsigmoid(logits)  # = -softplus(-logits)
    log_1mp = F.logsigmoid(-logits)  # = -softplus(logits)

    # Exclusive prefix-sum of log(1-p) along range (dim=0),
    # This is the transmittance, ∏_{i<j}(1-p_i) for all j
    logS_incl = torch.cumsum(log_1mp, dim=0)  # [nr, n_az, n_el], inclusive
    zeros = torch.zeros_like(logS_incl[:1])  # [1, n_az, n_el]
    logS_excl = torch.cat([zeros, logS_incl[:-1]], dim=0)  # [nr, n_az, n_el], exclusive

    # Weights for first-hit at j: w_j = p_j * ∏_{i<j}(1-p_i)
    log_w = log_p + logS_excl  # [nr, n_az, n_el]
    w = torch.exp(log_w)

    # Overflow (no-hit) weight: w_inf = ∏_i (1-p_i)
    log_w_inf = logS_incl[-1]  # [n_az, n_el]
    w_inf = torch.exp(log_w_inf)  # [n_az, n_el]

    # Concatenate overflow to make weights sum to ~1
    w_ext = torch.cat([w, w_inf.unsqueeze(0)], dim=0)  # [nr+1, n_az, n_el]

    # Extend r and refl with overflow bin (r_overflow, 0)
    r_ext = torch.cat(
        [
            r_vals.to(dtype=dtype, device=device)
            .unsqueeze(1)
            .unsqueeze(2)
            .expand(nr, n_az, n_el),
            torch.full((1, n_az, n_el), r_overflow, dtype=dtype, device=device),
        ],
        dim=0,
    )  # [nr+1, n_az, n_el]

    # Optional tiny renorm to exactly sum to 1 (helps float drift)
    w_sum = w_ext.sum(dim=0, keepdim=True) + 1e-12
    w_ext = w_ext / w_sum

    # Expectations (fully differentiable, finite everywhere)
    # Sum down the range for each ray
    r_exp = (w_ext * r_ext).sum(dim=0)  # [n_az, n_el]

    theta_sa = heights_cols[:, :, 0]  # [nr, n_az]
    rd_az_list = rd_az_beam[:, 0]  # [n_az]
    n_sa = _compute_polar_normals(theta_sa, rd_az_list, r_vals)  # [nr, n_az, 3]

    # Ray directions k(H,V)
    k = _ray_dir_from_polar(rd_az_beam, rd_el)  # [n_az, n_el, 3]

    # Broadcast normals and k to per-bin shapes
    n_full = n_sa.unsqueeze(2).expand(nr, n_az, n_el, 3)  # [nr, n_az, n_el, 3]
    k_full = k.unsqueeze(0).expand(nr, n_az, n_el, 3)  # [nr, n_az, n_el, 3]

    # Diffuse incidence cosine μ = max(0, n · (-k))
    mu = (-k_full * n_full).sum(dim=-1).clamp(min=0.0)  # [nr, n_az, n_el]

    # Specular retroreflection lobe
    nk = (n_full * k_full).sum(dim=-1, keepdim=True)  # [nr, n_az, n_el, 1]
    rdir = k_full - 2.0 * nk * n_full

    cos_psi = (rdir * (-k_full)).sum(dim=-1)  # [nr, n_az, n_el]
    # Stable small-angle surrogate: exp(-(1 - cosψ)/σ^2)
    sigma_psi = float(spec_sigma_deg) * (3.141592653589793 / 180.0)
    one_minus_cos = (1.0 - cos_psi).clamp_min(0.0)  # numerical safety
    spec = torch.exp(-one_minus_cos / (sigma_psi**2))

    # Backscatter intensity per bin
    rho_d = reflect_cols  # [nr, n_az, n_el]
    bs_bins = (
        rho_d * (mu**diffuse_exp) + (spec_kappa * rho_d) * spec
    )  # [nr, n_az, n_el]

    if apply_jacobian:
        # r_vals: [nr] -> [nr, n_az, n_el]
        r2 = (r_vals[:, None, None].clamp_min(1e-3)) ** 2
        mu_clamped = mu.clamp_min(1e-6)  # [nr, n_az, n_el]
        bs_bins = bs_bins * (r2 / mu_clamped)

    # Expected backscatter using hazard weights (overflow contributes 0)
    # Use the pre-overflow weights 'w' (shape [nr, n_az, n_el])
    bs_exp = (w * bs_bins).sum(dim=0)  # [n_az, n_el]

    return r_exp, bs_exp


def first_hit_soft_flat(
    heights_cols: torch.Tensor,  # [nr, n_az, n_el], angular elevation per bin
    rd_el: torch.Tensor,  # [n_az, n_el], ray elevation (radians)
    r_vals: torch.Tensor,  # [nr], **slant** ranges for each bin j
    reflect_cols: torch.Tensor,  # [nr, n_az, n_el]
    rd_az_beam: torch.Tensor,
    *,
    alpha: float = 500.0,  # start modest; anneal up during training
    r_overflow: float = None,  # fallback range if no hit; default = r_vals.max() * 1.05
    apply_jacobian: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Differentiable 'first exceedance' via hazard weights in log-space, implemented
    with flat reflectivity.
      logits_j = alpha * (heights_j - rd_el)
      p_j      = sigmoid(logits_j)
      w_j      = p_j * Π_{i<j} (1 - p_i)

    We add an overflow bin with weight w_inf = Π_i (1 - p_i), r = r_overflow, refl = 0.
    This keeps sum of weights = 1 and preserves gradients even when no-hit is likely.
    Returns:
      r_exp   : [n_az, n_el] (expected slant range of first hit; finite)
      refl_exp: [n_az, n_el] (expected reflectivity at first hit;
         0 if overflow dominates)
    """
    nr, n_az, n_el = heights_cols.shape
    device = heights_cols.device
    dtype = heights_cols.dtype

    if r_overflow is None:
        r_overflow = r_vals[-1].item() * 1.05

    # Positive values are a hit, negative is a miss
    logits = alpha * (heights_cols - rd_el.unsqueeze(0))  # [nr, n_az, n_el]

    # Log-probabilities for stability:
    log_p = F.logsigmoid(logits)  # = -softplus(-logits)
    log_1mp = F.logsigmoid(-logits)  # = -softplus(logits)

    # Exclusive prefix-sum of log(1-p) along range (dim=0),
    # This is the transmittance, ∏_{i<j}(1-p_i) for all j
    logS_incl = torch.cumsum(log_1mp, dim=0)  # [nr, n_az, n_el], inclusive
    zeros = torch.zeros_like(logS_incl[:1])  # [1, n_az, n_el]
    logS_excl = torch.cat([zeros, logS_incl[:-1]], dim=0)  # [nr, n_az, n_el], exclusive

    # Weights for first-hit at j: w_j = p_j * ∏_{i<j}(1-p_i)
    log_w = log_p + logS_excl  # [nr, n_az, n_el]
    w = torch.exp(log_w)

    # Overflow (no-hit) weight: w_inf = ∏_i (1-p_i)
    log_w_inf = logS_incl[-1]  # [n_az, n_el]
    w_inf = torch.exp(log_w_inf)  # [n_az, n_el]

    # Concatenate overflow to make weights sum to ~1
    w_ext = torch.cat([w, w_inf.unsqueeze(0)], dim=0)  # [nr+1, n_az, n_el]

    # Extend r and refl with overflow bin (r_overflow, 0)
    r_ext = torch.cat(
        [
            r_vals.to(dtype=dtype, device=device)
            .unsqueeze(1)
            .unsqueeze(2)
            .expand(nr, n_az, n_el),
            torch.full((1, n_az, n_el), r_overflow, dtype=dtype, device=device),
        ],
        dim=0,
    )  # [nr+1, n_az, n_el]

    # Optional tiny renorm to exactly sum to 1 (helps float drift)
    w_sum = w_ext.sum(dim=0, keepdim=True) + 1e-12
    w_ext = w_ext / w_sum

    # Expectations (fully differentiable, finite everywhere)
    # Sum down the range for each ray
    r_exp = (w_ext * r_ext).sum(dim=0)  # [n_az, n_el]

    refl_ext = torch.cat(
        [reflect_cols, torch.zeros((1, n_az, n_el), dtype=dtype, device=device)], dim=0
    )
    bs_exp = (w_ext * refl_ext).sum(dim=0)  # [n_az, n_el]

    return r_exp, bs_exp
