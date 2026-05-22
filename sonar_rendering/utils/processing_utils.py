from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def polar_to_cartesian(
    sonar_img,  # [range_bins, angle_bins]
    min_distance,
    max_distance,
    phi_min_deg,  # bearing from +Y axis if using atan2(X, Y)
    phi_max_deg,
    out_width,
    out_height,
):
    """
    Resample a polar sonar_img onto a Cartesian grid by mapping each output pixel
    to (range, bearing) and pulling the nearest polar bin.
    Wedge footprint depends ONLY on [min_distance, max_distance, phi_min, phi_max].

    Key detail: validity is computed on continuous indices (r_f, phi_f), not on
    rounded indices. That removes the ±0.5-bin expansion that made the wedge
    appear to 'widen' when H shrank.
    """
    sonar_img = np.asarray(sonar_img)
    H, W = sonar_img.shape
    if H < 1 or W < 1:
        raise ValueError("sonar_img must have H,W >= 1")

    phi_min = np.deg2rad(phi_min_deg)
    phi_max = np.deg2rad(phi_max_deg)

    # --- 1) Cartesian box enclosing the wedge (bearing from +Y) ---
    # Works for typical (small) sonar FOVs; keeps the view tight.
    x_min = np.tan(phi_min) * max_distance
    x_max = np.tan(phi_max) * max_distance
    y_min = min_distance * np.cos(max(abs(phi_min), abs(phi_max)))

    xs = np.linspace(x_min, x_max, out_width, dtype=np.float64)
    ys = np.linspace(y_min, max_distance, out_height, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="xy")

    # --- 2) Cartesian -> polar (bearing from +Y) ---
    R = np.hypot(X, Y)
    PHI = np.arctan2(X, Y)

    # --- 3) Continuous indices of nearest CENTER bin ---
    # Center-sampled: H points across [min_distance .. max_distance] inclusive.
    # Handle degenerate H=1/W=1 sensibly.
    dr = (max_distance - min_distance) / (H - 1) if H > 1 else 1.0
    dphi = (phi_max - phi_min) / (W - 1) if W > 1 else 1.0

    r_f = (R - min_distance) / dr if H > 1 else np.zeros_like(R)
    phi_f = (PHI - phi_min) / dphi if W > 1 else np.zeros_like(PHI)

    # --- 4) VALIDATE by continuous index ranges (no ±0.5 bin expansion) ---
    valid = (r_f >= 0.0) & (r_f <= (H - 1)) & (phi_f >= 0.0) & (phi_f <= (W - 1))

    # --- 5) Nearest-neighbor sampling after validation ---
    # Round-to-nearest only for indexing; within the valid set this cannot push
    # indices out of bounds (because r_f <= H-1, phi_f <= W-1).
    r_idx = np.rint(r_f).astype(np.int32)
    phi_idx = np.rint(phi_f).astype(np.int32)

    out = np.zeros((out_height, out_width), dtype=sonar_img.dtype)
    if np.any(valid):
        out[valid] = sonar_img[r_idx[valid], phi_idx[valid]]

    return out


def process_sonar_img(
    ech: torch.Tensor,  # [bins, az]
    eps: float = 1e-12,
    I0: float = 1.0,
    min_db: float = -40.0,
    max_db: float = 1.0,
    beta: float = 50.0,  # sharpness
) -> torch.Tensor:
    # ech_scaled = ech / 0.0
    ech_db = 20.0 * torch.log10(ech / I0 + eps)

    # soft clamp at the LOWER bound
    ech_db = min_db + (1.0 / beta) * F.softplus(beta * (ech_db - min_db))
    # soft clamp at the UPPER bound
    ech_db = max_db - (1.0 / beta) * F.softplus(beta * (max_db - ech_db))

    ech_norm = (ech_db - min_db) / (max_db - min_db)
    return ech_norm


def process_sonar_img_normal(
    ech: torch.Tensor,  # [bins, az], linear intensity AFTER physics (incl. R^-4)
    min_range: float,
    max_range: float,
    *,
    eps: float = 1e-12,
    tvg_gamma: float = 3.2,  # 2..4 typical
    k_log: float = 1.0,  # keep fixed; we adapt via geometric-mean gain
    beta: float = 50.0,  # soft clamp sharpness
    a_std: float = 1.5,  # lower window = mu - a*std (in dB)
    b_std: float = 2.5,  # upper window = mu + b*std (in dB)
) -> torch.Tensor:
    """
    Fully differentiable, range-aware, self-normalizing display mapping to [0,1].
    No content-standardization pre-log; all ops keep non-negativity.
    """
    B, A = ech.shape
    device, dtype = ech.device, ech.dtype

    # 1) Positive floor
    intensities = ech + eps  # linear intensity

    # 2) Fixed display TVG in range (use bins so it follows min/max)
    R_bins = torch.linspace(min_range, max_range, B, device=device, dtype=dtype)
    tvg = (R_bins.clamp_min(1e-3) ** tvg_gamma)[:, None]  # [bins,1]
    intensities = intensities * tvg

    # 3) Adaptive linear gain via geometric mean (scene- & range-invariant scaling)
    #    s_gm = exp(mean(log(I)))  (differentiable, robust)
    s_gm = torch.exp(torch.mean(torch.log(intensities)))
    I_scaled = intensities / (s_gm + eps)

    # 4) Log compression in intensity domain (10*log10 for intensity)
    #    Keep k_log fixed (default 1.0) since we already adapt with s_gm.
    I_db = 10.0 * torch.log10(1.0 + k_log * I_scaled)

    # 5) Soft window based on image stats in dB (all differentiable)
    mu = I_db.mean()
    sd = I_db.std().clamp_min(1e-6)
    db_lo = mu - a_std * sd
    db_hi = mu + b_std * sd

    # soft lower/upper clamps (smooth, monotone)
    I_db = db_lo + (1.0 / beta) * F.softplus(beta * (I_db - db_lo))
    I_db = db_hi - (1.0 / beta) * F.softplus(beta * (db_hi - I_db))

    # 6) Normalize 0..1 using the same soft window
    I_disp = ((I_db - db_lo) / (db_hi - db_lo + 1e-12)).clamp(0.0, 1.0)
    return I_disp
