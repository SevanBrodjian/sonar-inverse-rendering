import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import AutoMinorLocator, MaxNLocator


def get_max_plane(
    min_distance, max_distance, vertical_arclength_deg, horizontal_arclength_deg
):
    """
    Compute the plane that maximally fills the sonar frustum (tilt about +x only).

    Inputs:
      - min_distance, max_distance: meters
      - vertical_arclength_deg, horizontal_arclength_deg: degrees (full FOV)

    Returns:
      - tilt_deg: float  (degrees, >= 0; positive means the plane rises as you
      go forward along -z)
      - plane_point: x_intercept, typically negative
    """
    # Angles (radians)
    el_min = math.radians(-0.5 * float(vertical_arclength_deg))
    el_max = math.radians(+0.5 * float(vertical_arclength_deg))
    r_min = float(min_distance)
    r_max = float(max_distance)
    h_min = 0.0
    h_max = math.radians(+0.5 * float(horizontal_arclength_deg))

    # Two representative frustum points (camera at origin, looking down -z)
    x_max = r_max * math.cos(el_max) * math.sin(h_min)
    y_max = r_max * math.sin(el_max)
    z_max = -r_max * math.cos(el_max) * math.cos(h_min)

    x_min = r_min * math.cos(el_min) * math.sin(h_max)
    y_min = r_min * math.sin(el_min)
    z_min = -r_min * math.cos(el_min) * math.cos(h_max)

    p_max = np.array([x_max, y_max, z_max], dtype=float)
    p_min = np.array([x_min, y_min, z_min], dtype=float)

    d = p_max - p_min  # difference; only Y/Z matter for x-axis tilt

    # Normal constrained to the YZ plane (tilt about x only)
    n = np.array([0.0, d[2], -d[1]], dtype=float)

    # Plane: n · p = c
    c = float(n @ p_min)

    # z-intercept at x=0, y=0 => n_z * z = c
    eps = 1e-12
    if abs(n[2]) < eps:
        x_intercept = float("nan")  # degenerate (plane parallel to z-axis)
    else:
        x_intercept = c / n[2]

    # Tilt (radians): angle of the normal within YZ, from +Y toward +Z
    tilt_rad = math.atan2(float(n[2]), float(n[1]))

    # Map to (-pi/2, +pi/2] to represent pure x-axis tilt
    if tilt_rad > math.pi / 2:
        tilt_rad -= math.pi
    elif tilt_rad <= -math.pi / 2:
        tilt_rad += math.pi

    # Prefer upward planes: ensure non-negative tilt
    if tilt_rad < 0:
        tilt_rad = -tilt_rad

    tilt_deg = math.degrees(tilt_rad)

    return tilt_deg, x_intercept


def _fill_empty_bins_local_mean(img, nonempty_mask, iters=2):
    """
    Deterministic hole fill: for cells with no donors (mask==False),
    assign the mean of available 8-neighbors. Repeat a few passes.
    Leaves already-populated bins untouched (including true zeros).
    """
    H, W = img.shape
    out = img.copy()
    mask = nonempty_mask.copy()

    for _ in range(max(0, iters)):
        # accumulate neighbor sums and counts without wraparound
        neigh_sum = np.zeros_like(out, dtype=np.float64)
        neigh_cnt = np.zeros_like(out, dtype=np.int32)

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                y0 = max(0, dy)
                y1 = H + min(0, dy)
                x0 = max(0, dx)
                x1 = W + min(0, dx)

                ys = slice(y0, y1)
                xs = slice(x0, x1)
                ysd = slice(y0 - dy, y1 - dy)
                xsd = slice(x0 - dx, x1 - dx)

                neigh_sum[ys, xs] += out[ysd, xsd] * mask[ysd, xsd]
                neigh_cnt[ys, xs] += mask[ysd, xsd]

        fillable = (~mask) & (neigh_cnt > 0)
        if not np.any(fillable):
            break

        out[fillable] = neigh_sum[fillable] / neigh_cnt[fillable]
        mask[fillable] = True  # newly filled become valid donors next pass

    return out


def polar_height_image(
    heights,
    meta,
    plane_point_m,  # (x,y,z) meters
    plane_tilt_deg,  # tilt about +Y in degrees
    min_range,
    max_range,  # meters
    min_az_deg,
    max_az_deg,  # degrees
    min_el_deg,
    max_el_deg,  # degrees
    az_bins,
    range_bins,
    require_in_front=True,
    aggregator="mean",  # "mean" | "min" | "max" | "nearest"
    fill_iters=2,  # small, deterministic hole-filling passes
):
    """
    Camera at origin, looking along -X. +Y right, +Z up.
    Frustum test on flat plane (h=0); binning uses heighted points.
    Output image shape: [range_bins, az_bins] (range = rows, az = cols).
    """

    # ---- units & grid ----
    syx = meta["grid_spacing_cm"] * 0.01  # cm -> m
    Hm = heights.astype(np.float64)
    if meta.get("height_units", "cm") == "cm":
        Hm *= 0.01  # cm -> m

    ny, nx = meta["num_y"], meta["num_x"]
    assert Hm.shape == (ny, nx), f"heights {Hm.shape} vs meta {(ny, nx)}"

    # grid centered at (0,0,0) BEFORE transform
    X = (np.arange(nx) - (nx - 1) / 2.0) * syx  # along long axis
    Y = (np.arange(ny) - (ny - 1) / 2.0) * syx  # lateral
    X, Y = np.meshgrid(X, Y)  # [ny, nx]

    # ---- rotate (about +Y), then translate ----
    th = np.deg2rad(plane_tilt_deg)
    c, s = np.cos(th), np.sin(th)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)

    u = Ry @ np.array([1.0, 0.0, 0.0])  # plane X
    v = Ry @ np.array([0.0, 1.0, 0.0])  # plane Y
    n = Ry @ np.array([0.0, 0.0, 1.0])  # plane normal (height direction)

    T = np.asarray(plane_point_m, dtype=np.float64).reshape(1, 1, 3)

    # world points with heights
    P_full = (
        u.reshape(1, 1, 3) * X[..., None]
        + v.reshape(1, 1, 3) * Y[..., None]
        + n.reshape(1, 1, 3) * Hm[..., None]
        + T
    )  # [ny, nx, 3]

    # flat plane (h=0) for frustum test
    P0 = (
        u.reshape(1, 1, 3) * X[..., None] + v.reshape(1, 1, 3) * Y[..., None] + T
    )  # [ny, nx, 3]

    # camera components for flat plane
    Px0, Py0, Pz0 = P0[..., 0], P0[..., 1], P0[..., 2]
    f0 = -Px0
    r0 = +Py0
    u0 = +Pz0
    rng0 = np.sqrt(Px0 * Px0 + Py0 * Py0 + Pz0 * Pz0)
    az0_deg = np.rad2deg(np.arctan2(r0, f0))
    el0_deg = np.rad2deg(np.arctan2(u0, np.sqrt(f0 * f0 + r0 * r0)))

    base = (f0 > 0) if require_in_front else np.ones_like(rng0, bool)
    frustum_mask = (
        base
        & (rng0 >= min_range)
        & (rng0 <= max_range)
        & (az0_deg >= min_az_deg)
        & (az0_deg <= max_az_deg)
        & (el0_deg >= min_el_deg)
        & (el0_deg <= max_el_deg)
    )

    # ---- compute az/range from HEIGHTED points for binning ----
    Px, Py, Pz = P_full[..., 0], P_full[..., 1], P_full[..., 2]
    f = -Px
    r = +Py
    # u_ = +Pz
    rng = np.sqrt(Px * Px + Py * Py + Pz * Pz)
    az_deg = np.rad2deg(np.arctan2(r, f))

    sel = frustum_mask
    if not np.any(sel):
        return np.zeros((range_bins, az_bins), dtype=np.float64)

    rng_sel = rng[sel]
    az_sel = az_deg[sel]
    H_sel = Hm[sel]

    # ---- bin edges ----
    az_edges = np.linspace(min_az_deg, max_az_deg, az_bins + 1)
    rng_edges = np.linspace(min_range, max_range, range_bins + 1)

    # digitize -> bin indices in [0, bins-1]
    az_idx = np.digitize(az_sel, az_edges) - 1
    rng_idx = np.digitize(rng_sel, rng_edges) - 1

    valid = (az_idx >= 0) & (az_idx < az_bins) & (rng_idx >= 0) & (rng_idx < range_bins)
    if not np.any(valid):
        return np.zeros((range_bins, az_bins), dtype=np.float64)

    az_idx = az_idx[valid]
    rng_idx = rng_idx[valid]
    H_sel = H_sel[valid]
    rng_sel = rng_sel[valid]  # for 'nearest' if needed

    # ----- linearize in RANGE-MAJOR order (range = rows, az = cols) -----
    lin = rng_idx * az_bins + az_idx
    nlin = range_bins * az_bins

    # always compute coverage so we can fill ONLY the truly empty bins later
    coverage_1d = np.bincount(lin, minlength=nlin)

    # ---- aggregate ----
    img = np.zeros(nlin, dtype=np.float64)

    if aggregator == "mean":
        sums = np.bincount(lin, weights=H_sel, minlength=nlin)
        counts = coverage_1d
        with np.errstate(invalid="ignore", divide="ignore"):
            img = np.where(counts > 0, sums / counts, 0.0)

    elif aggregator == "min":
        img = np.full(nlin, np.inf, dtype=np.float64)
        np.minimum.at(img, lin, H_sel)
        img[~np.isfinite(img)] = 0.0

    elif aggregator == "max":
        img = np.full(nlin, -np.inf, dtype=np.float64)
        np.maximum.at(img, lin, H_sel)
        img[~np.isfinite(img)] = 0.0

    elif aggregator == "nearest":
        rng_centers = 0.5 * (rng_edges[:-1] + rng_edges[1:])
        best = {}  # key -> (distance, height)
        for a, g, h, rr in zip(az_idx, rng_idx, H_sel, rng_sel):
            key = g * az_bins + a
            d = abs(rr - rng_centers[g])  # range-only distance to bin center
            if (key not in best) or (d < best[key][0]):
                best[key] = (d, h)
        for key, (_, h) in best.items():
            img[key] = h
        # untouched bins remain 0.0
    else:
        raise ValueError("aggregator must be one of: 'mean', 'min', 'max', 'nearest'")

    # reshape and fill only bins with zero coverage (true holes), not legitimate zeros
    img = img.reshape(range_bins, az_bins)
    cov = coverage_1d.reshape(range_bins, az_bins) > 0

    if fill_iters > 0:
        img = _fill_empty_bins_local_mean(img, cov, iters=fill_iters)

    return img


def azimuth_centers(min_deg, max_deg, bins):
    edges = np.linspace(min_deg, max_deg, bins + 1, dtype=np.float64)
    return 0.5 * (edges[:-1] + edges[1:])  # [bins]


def range_centers(min_range, max_range, range_bins):
    edges = np.linspace(min_range, max_range, range_bins + 1, dtype=np.float64)
    return 0.5 * (edges[:-1] + edges[1:])  # [range_bins]


def base_plane_elevation(
    min_range,
    max_range,
    range_bins,
    min_az_deg,
    max_az_deg,
    az_bins,
    plane_tilt_deg,
    x_intercept,
):
    """
    Compute the base-plane elevation at each polar bin center.

    Geometry:
      Plane: z = -tan(tilt) * (x - x_intercept)
      Camera at origin, looking -X. Azimuth φ measured via atan2(Y, forward),
      where forward f = -X (same as your code). Elevation θ = atan2(Z, sqrt(f^2+Y^2)).

    For each bin center (R, φ), we solve for θ such that the ray at distance R
    hits the plane. Closed form:
        Let t = tan(tilt), A = t * cos(φ), M = sqrt(1 + A^2), B = t * x_intercept / R.
        Then θ_base = atan(A) + asin( B / M ).
    Base vertical height is z_base = R * sin(θ_base).

    Returns:
      base_z_m        : [range_bins, az_bins] vertical meters
      base_theta_rad  : [range_bins, az_bins] radians
    """
    # Centers
    R = range_centers(min_range, max_range, range_bins)[:, None]  # [R,1]
    phi = np.deg2rad(azimuth_centers(min_az_deg, max_az_deg, az_bins))[None, :]  # [1,A]

    tilt = np.deg2rad(plane_tilt_deg)
    t = np.tan(tilt)

    A = t * np.cos(phi)  # [R,A] via broadcast
    M = np.sqrt(1.0 + A * A)
    B = (t * x_intercept) / np.maximum(R, 1e-12)

    # Numerical safety for asin
    arg = np.clip(B / M, -1.0, 1.0)
    base_theta = np.arctan(A) + np.arcsin(arg)  # [R,A]
    base_z = R * np.sin(base_theta)  # [R,A]

    return base_z, base_theta


def add_base_elevation(
    deviations_m,  # [range_bins, az_bins], along plane normal (meters)
    deviations_rad,  # [range_bins, az_bins], elevation deviation (radians)
    min_range,
    max_range,
    range_bins,
    min_az_deg,
    max_az_deg,
    az_bins,
    plane_tilt_deg,
    x_intercept,
):
    """
    Combine base-plane elevation with per-bin deviations.

    Returns:
      actual_z_cm        : [range_bins, az_bins] vertical centimeters (0 = sonar level)
      actual_theta_rad   : [range_bins, az_bins] elevation radians (0 = eye level)
    """
    base_z_m, base_theta = base_plane_elevation(
        min_range,
        max_range,
        range_bins,
        min_az_deg,
        max_az_deg,
        az_bins,
        plane_tilt_deg,
        x_intercept,
    )

    # Convert along-normal deviation to vertical (z) via cos(tilt)
    tilt = np.deg2rad(plane_tilt_deg)
    vertical_dev_m = deviations_m * np.cos(tilt)

    actual_z_m = base_z_m + vertical_dev_m
    actual_theta_rad = base_theta + deviations_rad
    return actual_z_m, actual_theta_rad


def meters_to_elev_radians(
    img_m,  # [range_bins, az_bins] heights in meters (along plane normal)
    min_range,
    max_range,
    range_bins,
    plane_tilt_deg,  # tilt about +Y (degrees)
):
    """
    Converts per-bin height (m along plane normal) to elevation deviation (rad).
    Uses Δθ = atan( cos(tilt) * h / R_center ).
    """
    rb, az_bins = img_m.shape
    assert rb == range_bins, "range_bins mismatch"

    R = range_centers(min_range, max_range, range_bins)[:, None]  # [range_bins, 1]
    tilt = np.deg2rad(plane_tilt_deg)
    c = np.cos(tilt)

    eps = 1e-12  # avoid divide-by-zero at R=0
    return np.arctan((c * img_m) / np.maximum(R, eps))  # [range_bins, az_bins]


def elev_radians_to_meters(
    img_rad,  # [range_bins, az_bins] elevation deviations (rad)
    min_range,
    max_range,
    range_bins,
    plane_tilt_deg,  # tilt about +Y (degrees)
):
    """
    Inverse of the above: h = tan(Δθ) * R_center / cos(tilt).
    Returns height in meters ALONG THE PLANE NORMAL.

    If you stored world-Z instead of along-normal height, multiply by cos(tilt)
    instead of dividing.
    """
    rb, az_bins = img_rad.shape
    assert rb == range_bins, "range_bins mismatch"

    R = range_centers(min_range, max_range, range_bins)[:, None]  # [range_bins, 1]
    tilt = np.deg2rad(plane_tilt_deg)
    c = np.cos(tilt)

    eps = 1e-12  # avoid divide-by-zero at cos(tilt)=0
    return np.tan(img_rad) * R / np.maximum(c, eps)  # [range_bins, az_bins]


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


def points_in_sonar_frustum(
    heights,
    meta,
    plane_point_m,  # (x,y,z) meters
    plane_tilt_deg,  # tilt about +Y in degrees
    min_range,
    max_range,  # meters
    min_az_deg,
    max_az_deg,  # degrees
    min_el_deg,
    max_el_deg,  # degrees
    require_in_front=True,  # f>0 (points in front of camera)
):
    """
    Camera at origin, looking along -X. +Y right, +Z up.

    Accepts heights shaped either [ny, nx] (y-then-x) or [nx, ny] (x-then-y).
    Returns:
      - mask in the SAME orientation as the input heights
      - indices consistent with that mask
      - flat & heighted world points matching the mask orientation
    """
    # ----- units / grid -----
    syx = meta["grid_spacing_cm"] * 0.01  # e.g., 0.5 cm -> 0.005 m
    Hm = heights.astype(np.float64)
    if meta.get("height_units", "cm") == "cm":
        Hm *= 0.01  # cm -> m

    ny, nx = int(meta["num_y"]), int(meta["num_x"])

    # Accept either [ny, nx] or [nx, ny]; normalize to internal [ny, nx]
    if Hm.shape == (ny, nx):
        H_int = Hm
        transposed_in = False
    elif Hm.shape == (nx, ny):
        H_int = Hm.T
        transposed_in = True
    else:
        raise ValueError(
            f"heights {Hm.shape} does not match (ny,nx)=({ny},{nx}) or \
                (nx,ny)=({nx},{ny})"
        )

    # Grid centered at origin BEFORE transform: X along long axis, Y lateral
    X = (np.arange(nx) - (nx - 1) / 2.0) * syx
    Y = (np.arange(ny) - (ny - 1) / 2.0) * syx
    X, Y = np.meshgrid(X, Y)  # [ny, nx]

    # ----- rotate (about +Y), then translate -----
    th = np.deg2rad(plane_tilt_deg)
    c, s = np.cos(th), np.sin(th)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)

    # Rotated basis
    u = Ry @ np.array([1.0, 0.0, 0.0])  # plane X
    v = Ry @ np.array([0.0, 1.0, 0.0])  # plane Y
    n = Ry @ np.array([0.0, 0.0, 1.0])  # plane normal (height direction)

    T = np.asarray(plane_point_m, dtype=np.float64).reshape(1, 1, 3)

    # World points with heights (internal orientation [ny, nx])
    P_full = (
        u.reshape(1, 1, 3) * X[..., None]
        + v.reshape(1, 1, 3) * Y[..., None]
        + n.reshape(1, 1, 3) * H_int[..., None]
        + T
    )  # [ny, nx, 3]

    # Flat plane (h=0) for frustum test
    P0 = (
        u.reshape(1, 1, 3) * X[..., None] + v.reshape(1, 1, 3) * Y[..., None] + T
    )  # [ny, nx, 3]

    # Camera components for flat plane
    Px0, Py0, Pz0 = P0[..., 0], P0[..., 1], P0[..., 2]
    f0 = -Px0  # forward (+ when in front)
    r0 = +Py0  # right
    u0 = +Pz0  # up

    rng0 = np.sqrt(Px0 * Px0 + Py0 * Py0 + Pz0 * Pz0)
    az0 = np.arctan2(r0, f0)
    el0 = np.arctan2(u0, np.sqrt(f0 * f0 + r0 * r0))

    az0_deg = np.rad2deg(az0)
    el0_deg = np.rad2deg(el0)

    base = (f0 > 0) if require_in_front else np.ones_like(rng0, dtype=bool)
    mask_int = (
        base
        & (rng0 >= min_range)
        & (rng0 <= max_range)
        & (az0_deg >= min_az_deg)
        & (az0_deg <= max_az_deg)
        & (el0_deg >= min_el_deg)
        & (el0_deg <= max_el_deg)
    )

    # If the user passed heights as [nx, ny], return everything in that orientation
    if transposed_in:
        mask_out = mask_int.T
        P0_out = np.transpose(P0, (1, 0, 2))
        Pf_out = np.transpose(P_full, (1, 0, 2))
    else:
        mask_out = mask_int
        P0_out = P0
        Pf_out = P_full

    return {
        "mask": mask_out,  # boolean mask in input orientation
        "indices": np.argwhere(mask_out),  # (row, col) for that orientation
        "points_flat_world": P0_out[mask_out],  # [K,3] (h=0), aligned with mask_out
        "points_heighted_world": Pf_out[
            mask_out
        ],  # [K,3] (with heights), aligned with mask_out
        "basis": {"u": u, "v": v, "n": n},
        "diagnostics": {
            "flat_range_minmax_m": (float(rng0.min()), float(rng0.max())),
            "flat_az_minmax_deg": (float(az0_deg.min()), float(az0_deg.max())),
            "flat_el_minmax_deg": (float(el0_deg.min()), float(el0_deg.max())),
        },
    }


def scatter_pred_heights(pred_raw, gt_raw, title="Reconstructed Heightmap Scatterplot"):
    # Flatten
    pred = pred_raw.view(-1)
    gt = gt_raw.view(-1)

    # Mask invalid/NaN/Inf
    mask = torch.isfinite(pred) & torch.isfinite(gt)
    pred = pred[mask]
    gt = gt[mask]

    # Handle empty mask early
    if pred.numel() == 0:
        print("No finite values to plot.")
        return

    # ----- Coefficient of determination (R^2) -----
    gt_mean = gt.mean()
    sse = torch.sum((gt - pred) ** 2)
    sst = torch.sum((gt - gt_mean) ** 2)

    if sst.item() > 0.0:
        R2 = 1.0 - (sse / sst)
    else:
        R2 = torch.tensor(1.0 if torch.allclose(pred, gt) else 0.0, dtype=pred.dtype)

    # ----- Pearson correlation squared (r^2) -----
    pred_c = pred - pred.mean()
    gt_c = gt - gt.mean()
    denom = torch.linalg.vector_norm(pred_c) * torch.linalg.vector_norm(gt_c)
    if denom.item() > 0.0:
        r = torch.sum(pred_c * gt_c) / denom
        r2 = r**2
    else:
        r2 = torch.tensor(1.0, dtype=pred.dtype)

    # Plot
    plt.figure()
    plt.scatter(gt.cpu().numpy(), pred.cpu().numpy(), s=1, alpha=0.5)
    plt.ylabel("Predicted Heights (rad)")
    plt.xlabel("GT Heights (rad)")
    plt.title(f"{title}\n$R^2$ = {R2.item():.4f}, $r^2$ = {r2.item():.4f}")

    # limits from actual data (safe to .item() now)
    xmin = pred.min().item()
    xmax = pred.max().item()
    ymin = gt.min().item()
    ymax = gt.max().item()

    # identity line on (x=gt, y=pred) axes
    low = max(xmin, ymin)
    high = min(xmax, ymax)
    if low < high:
        plt.plot([low, high], [low, high], "k-", linewidth=1.5)

    # OLS best-fit of gt = a * pred + b, drawn on (x=gt, y=pred)
    denom_a = torch.sum((pred - pred.mean()) ** 2)
    if denom_a.item() > 0.0:
        a = torch.sum((pred - pred.mean()) * (gt - gt.mean())) / denom_a
        b = gt.mean() - a * pred.mean()
        xs = torch.linspace(xmin, xmax, 200)  # pred range
        ys = a * xs + b  # gt
        plt.plot(ys.cpu().numpy(), xs.cpu().numpy(), "r-", linewidth=1.5)

    plt.tight_layout()
    plt.show()

    print(f"R^2 (coef. of determination): {R2.item():.6f}")
    print(f"r^2 (squared Pearson corr.): {r2.item():.6f}")


def plot_error_diagnostics(
    pred, gt, *, r_vals=None, az_vals=None, bins=50, title_prefix=None
):
    """
    pred, gt: torch.Tensor or np.ndarray of shape [R, Az]
    r_vals:   optional 1D array-like of length R for y-axis labeling (e.g., range
    in meters)
    az_vals:  optional 1D array-like of length Az for x-axis labeling (e.g.,
    azimuth in degrees)
    bins:     number of bins for RMSE vs. ground-truth plot
    """

    # Convert to numpy and validate shape
    def to_np(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().float().numpy()
        return np.asarray(x)

    pred = to_np(pred)
    gt = to_np(gt)

    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    # Mask non-finite entries consistently
    finite_mask = np.isfinite(pred) & np.isfinite(gt)
    if not finite_mask.any():
        raise ValueError("All values are non-finite after masking.")

    # Error map
    err = np.empty_like(pred, dtype=np.float32)
    err[:] = np.nan
    err[finite_mask] = (pred - gt)[finite_mask]

    R, AZ = pred.shape

    # --- RMSE per row (across azimuth) ---
    # sqrt(mean(err^2 over azimuth))
    rmse_per_row = np.sqrt(np.nanmean(err**2, axis=1))

    # Axis extents for imshow
    if r_vals is not None:
        r_vals = np.asarray(r_vals)
        if r_vals.shape[0] != R:
            raise ValueError("r_vals length must match number of rows R.")
        y0, y1 = float(r_vals.min()), float(r_vals.max())
    else:
        y0, y1 = 0, R - 1

    if az_vals is not None:
        az_vals = np.asarray(az_vals)
        if az_vals.shape[0] != AZ:
            raise ValueError("az_vals length must match number of columns Az.")
        x0, x1 = float(az_vals.min()), float(az_vals.max())
    else:
        x0, x1 = 0, AZ - 1

    # --- RMSE as a function of gt (binned) ---
    gt_flat = gt[finite_mask].ravel()
    err_flat2 = (pred[finite_mask].ravel() - gt_flat) ** 2

    # Bin edges and centers
    lo, hi = np.nanmin(gt_flat), np.nanmax(gt_flat)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        # Degenerate case: all gt are same value
        bin_centers = np.array([lo], dtype=float)
        rmse_vs_gt = np.array([np.sqrt(np.nanmean(err_flat2))], dtype=float)
    else:
        edges = np.linspace(lo, hi, bins + 1)
        idx = np.digitize(gt_flat, edges) - 1  # bin indices 0..bins-1

        rmse_vs_gt = np.full(bins, np.nan, dtype=float)
        bin_centers = 0.5 * (edges[:-1] + edges[1:])
        for b in range(bins):
            mask_b = idx == b
            if np.any(mask_b):
                rmse_vs_gt[b] = np.sqrt(np.nanmean(err_flat2[mask_b]))

        # Drop empty bins (all-NaN) to keep the curve clean
        valid_bins = np.isfinite(rmse_vs_gt)
        rmse_vs_gt = rmse_vs_gt[valid_bins]
        bin_centers = bin_centers[valid_bins]

    # --- Plotting ---
    fig = plt.figure(figsize=(12, 9))

    # 1) Heatmap of error
    ax1 = plt.subplot(2, 2, 1)
    im = ax1.imshow(
        err,
        origin="lower",
        aspect="auto",
        extent=[x0, x1, y0, y1],
        vmin=np.nanpercentile(err, 2.0),
        vmax=np.nanpercentile(err, 98.0),
    )
    cbar = plt.colorbar(im, ax=ax1)
    cbar.set_label("Error (pred - gt)")
    ax1.set_xlabel("Azimuth" + (" (units)" if az_vals is None else ""))
    ax1.set_ylabel("Range" + (" (index)" if r_vals is None else ""))
    ax1.set_title((title_prefix + " - ") if title_prefix else "" + "Error Heatmap")

    # 2) RMSE per row (across azimuth)
    ax2 = plt.subplot(2, 2, 2)
    x_row = r_vals if r_vals is not None else np.arange(R)
    ax2.plot(x_row, rmse_per_row)
    ax2.set_xlabel("Range" + ("" if r_vals is not None else " (row index)"))
    ax2.set_ylabel("RMSE across azimuth")
    ax2.set_title("Row-wise RMSE (across azimuth)")

    # 3) RMSE vs ground-truth value (binned)
    ax3 = plt.subplot(2, 1, 2)
    ax3.plot(bin_centers, rmse_vs_gt)
    ax3.set_xlabel("Ground truth value (gt)")
    ax3.set_ylabel("RMSE")
    ax3.set_title("RMSE vs. Ground Truth (binned)")

    fig.tight_layout()
    return {
        "error_map": err,
        "rmse_per_row": rmse_per_row,
        "rmse_vs_gt_bins": bin_centers,
        "rmse_vs_gt": rmse_vs_gt,
        "figure": fig,
    }


def _perlin_value(U, V, fU, fV, *, device="cpu", seed=None):
    """
    Classic 2D gradient Perlin sampled at (U,V) in [0,1]^2, with fU/fV cycles
    across the unit square. Returns tensor same shape as U.
    """
    device = torch.device(device)
    # lattice size just large enough to cover cell indices touched by fU/fV
    gU = max(2, int(math.floor(max(fU, 0.0))) + 2)
    gV = max(2, int(math.floor(max(fV, 0.0))) + 2)

    rng = torch.Generator(device=device)
    if seed is not None:
        rng.manual_seed(int(seed))

    # random unit gradients at lattice points [gU,gV,2]
    theta = 2 * math.pi * torch.rand((gU, gV), generator=rng, device=device)
    grad = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)

    # coordinates in lattice space
    X = U * fU
    Y = V * fV

    # cell indices and local coords
    i = torch.clamp(torch.floor(X).to(torch.long), 0, gU - 2)
    j = torch.clamp(torch.floor(Y).to(torch.long), 0, gV - 2)
    tx = X - i.float()
    ty = Y - j.float()

    # quintic fade
    fade = lambda t: t * t * t * (t * (t * 6 - 15) + 10)
    sx, sy = fade(tx), fade(ty)

    # gather gradients
    g00 = grad[i, j]
    g10 = grad[i + 1, j]
    g01 = grad[i, j + 1]
    g11 = grad[i + 1, j + 1]

    # distance vectors to corners
    def _dot(g, dx, dy):
        return g[..., 0] * dx + g[..., 1] * dy

    d00 = _dot(g00, tx, ty)
    d10 = _dot(g10, tx - 1.0, ty)
    d01 = _dot(g01, tx, ty - 1.0)
    d11 = _dot(g11, tx - 1.0, ty - 1.0)

    nx0 = d00 + sx * (d10 - d00)
    nx1 = d01 + sx * (d11 - d01)
    n = nx0 + sy * (nx1 - nx0)
    return n


# --- main ------------------------------------------------------------------


def cartesian_perlin_deviation_radians(
    min_range: float,
    max_range: float,
    range_bins: int,
    beam_centers_deg: torch.Tensor,  # [az_bins], degrees
    *,
    amp_cm: float,  # amplitude in centimeters, ±amp_cm mapped in meters before radians
    freq: (
        float | tuple[float, float]
    ),  # cycles across the Cartesian X and Z extents; scalar or (fx,fz)
    pad_front: int = 0,
    plane_tilt_deg: float = 0.0,  # for meters->radians conversion
    device: str | torch.device = "cpu",
    seed: int | None = None,
) -> torch.Tensor:
    """
    Build Perlin on the plane's X–Z footprint (meters), sample at (range, azimuth)
    bin centers (with near-range padding), crop to [range_bins, az_bins], then
    convert to elevation radians using meters_to_elev_radians.

    Returns: torch.FloatTensor [range_bins, az_bins] in radians (CPU tensor).
    """
    device = torch.device(device)
    # az_bins = int(beam_centers_deg.numel())

    # --- padded R centers ---
    if range_bins == 1:
        dr = 0.0
        pad_bins = 0
        r_centers_pad = torch.tensor([min_range], dtype=torch.float32, device=device)
    else:
        dr = (max_range - min_range) / float(range_bins - 1)
        pad_bins = max(int(pad_front), 0)
        r0 = float(min_range) - dr * pad_bins
        nR_pad = range_bins + pad_bins
        r_centers_pad = torch.linspace(
            r0, r0 + dr * (nR_pad - 1), nR_pad, device=device
        )

    # azimuth centers (radians)
    H = torch.deg2rad(beam_centers_deg.to(device=device).to(torch.float32))  # [az_bins]

    # meshgrid of (R,H)
    R, PHI = torch.meshgrid(r_centers_pad, H, indexing="ij")  # [nR_pad, az_bins]

    # Cartesian footprint in meters (XZ plane around the sensor)
    # Choose a conventional mapping: X forward, Z to the left
    # (any fixed convention is fine for texture coords)
    X = R * torch.cos(PHI)  # [nR_pad, az_bins]
    Z = R * torch.sin(PHI)

    # normalize to [0,1] over the footprint so freq = cycles across the extent
    x_min, x_max = X.min(), X.max()
    z_min, z_max = Z.min(), Z.max()
    Lx = torch.clamp(x_max - x_min, min=1e-6)
    Lz = torch.clamp(z_max - z_min, min=1e-6)
    U = (X - x_min) / Lx
    V = (Z - z_min) / Lz

    # frequencies (cycles across the whole footprint)
    if isinstance(freq, (tuple, list)):
        fU, fV = float(freq[0]), float(freq[1])
    else:
        fU = fV = float(freq)

    # Perlin in Cartesian uv (meters -> normalized -> cycles)
    n = _perlin_value(U, V, fU=fU, fV=fV, device=device, seed=seed)

    # Normalize so amp sets the L-infty (peak) in meters
    n = n - n.mean()
    n_max = torch.clamp(n.abs().max(), min=1e-6)
    n = n / n_max

    dev_m_padded = (amp_cm / 100.0) * n  # meters

    # crop off the pad rows so final shape = [range_bins, az_bins]
    dev_m = (
        dev_m_padded[pad_bins:, :]
        if (range_bins > 1 and pad_bins > 0)
        else dev_m_padded
    )
    if dev_m.shape[0] != range_bins:
        dev_m = dev_m[:range_bins, :]

    # meters -> radians at bin centers (uses your helper; returns numpy)
    dev_rad_np = meters_to_elev_radians(
        dev_m.detach().cpu().numpy(),
        min_range=min_range,
        max_range=max_range,
        range_bins=range_bins,
        plane_tilt_deg=plane_tilt_deg,
    )
    return torch.from_numpy(dev_rad_np).to(torch.float32)


def plot_azimuth_profiles(
    stacks_cm,  # list of [binsR, binsA] tensors/ndarrays (heights in cm)
    labels,  # list[str], same length as stacks_cm
    minR,
    maxR,  # float meters, range axis
    plot_n=1,  # number of azimuth beams to plot (linearly sampled)
    az_indices=None,  # optional explicit list/array of beam indices to plot
    beam_centers_deg=None,  # optional array-like of length binsA for annotation
    figsize=None,  # optional figure size; defaults chosen from plot_n
    suptitle_prefix=None,  # optional overall title
):
    """
    Create one figure per azimuth beam. In each figure, overlay all configurations
    (stacks_cm[i] with labels[i]) as height (cm) vs range (m) curves.

    Returns: (figs, axes, chosen_indices)
      - figs: list of matplotlib Figure objects (length = number of beams plotted)
      - axes: list of Axes objects (same length)
      - chosen_indices: numpy array of azimuth indices that were plotted
    """

    # --- validate & normalize inputs ---
    assert len(stacks_cm) == len(
        labels
    ), "stacks_cm and labels must have the same length."
    if len(stacks_cm) == 0:
        raise ValueError("stacks_cm is empty.")

    stacks_np = []
    base_shape = None
    for x in stacks_cm:
        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        x = np.asarray(x)
        if x.ndim != 2:
            raise ValueError("Each entry in stacks_cm must have shape [binsR, binsA].")
        if base_shape is None:
            base_shape = x.shape
        if x.shape != base_shape:
            raise ValueError(
                f"All stacks must share the same shape. Got {x.shape} vs {base_shape}."
            )
        stacks_np.append(x)

    binsR, binsA = base_shape
    r = np.linspace(float(minR), float(maxR), binsR)

    # --- choose azimuth beams ---
    if az_indices is None:
        plot_n = int(max(1, min(plot_n, binsA)))
        az_indices = np.linspace(0, binsA - 1, plot_n, dtype=int)
    else:
        az_indices = np.asarray(az_indices, dtype=int)
        az_indices = np.clip(az_indices, 0, binsA - 1)

    # --- global y-limits across selected beams for consistent comparison ---
    y_min, y_max = np.inf, -np.inf
    for j in az_indices:
        for arr in stacks_np:
            col = arr[:, j]
            if np.any(np.isfinite(col)):
                y_min = min(y_min, np.nanmin(col))
                y_max = max(y_max, np.nanmax(col))
    if not np.isfinite(y_min) or not np.isfinite(y_max):
        y_min, y_max = 0.0, 1.0
    if y_max == y_min:
        y_max = y_min + 1.0
    y_margin = 0.05 * (y_max - y_min)
    y_lim = (y_min - y_margin, y_max + y_margin)

    # --- line styles for overlaid configs ---
    line_styles = ["-", "--", "-", "-."]

    figs, axes_list = [], []
    for j in az_indices:
        fig, ax = plt.subplots(figsize=figsize)

        for i, arr in enumerate(stacks_np):
            y = arr[:, j]
            ax.plot(
                r,
                y,
                line_styles[i % len(line_styles)],
                linewidth=2.0,
                label=labels[i],
                alpha=0.95,
            )

        # Title and annotations
        if beam_centers_deg is not None and len(beam_centers_deg) == binsA:
            beam_title = f"Beam {j}  ({float(beam_centers_deg[j]):.1f}°)"
        else:
            beam_title = f"Beam {j}"
        if suptitle_prefix:
            ax.set_title(f"{suptitle_prefix} — {beam_title}", fontsize=12)
        else:
            ax.set_title(beam_title, fontsize=12)

        # Axes styling
        ax.set_xlabel("Range (m)", fontsize=11)
        ax.set_ylabel("Height (cm)", fontsize=11)
        ax.set_ylim(*y_lim)
        ax.grid(True, which="major", linewidth=0.8, alpha=0.35)
        ax.grid(True, which="minor", linewidth=0.5, alpha=0.2)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))

        # Legend
        leg = ax.legend(frameon=False, fontsize=10, loc="best")
        if leg is not None:
            for lh in leg.legend_handles:
                lh.set_linewidth(2.2)

        fig.tight_layout()
        figs.append(fig)
        axes_list.append(ax)

    return figs, axes_list, az_indices
