import numpy as np
from scipy.spatial import cKDTree


def get_range_centers(min_r, max_r, bins):
    edges = np.linspace(min_r, max_r, bins + 1, dtype=np.float64)
    return 0.5 * (edges[:-1] + edges[1:])  # [bins]


def spherical_points(r, az, el):
    """
    Converts spherical polar coordinates to 3D Cartesian.
    r:  [nr, 1]
    az: [1, naz]  (radians)
    el: [nr, naz] (radians)
    returns: [nr, naz, 3]
    """
    ce = np.cos(el)
    se = np.sin(el)
    sa = np.sin(az)
    ca = np.cos(az)
    x = r * ce * sa
    y = r * se
    z = -r * ce * ca
    return np.stack([x, y, z], axis=-1)


def base_elevation_from_plane(
    plane_normal,
    plane_point,
    r_centers_m,
    az_centers_rad,
    el_fov_deg=None,  # optional: constrain solution to [-el_fov/2, +el_fov/2]
    eps=1e-12,
):
    """
    Returns el_base[nr, naz] such that p(r,az,el_base) lies on the plane.

    IMPORTANT: chooses arcsin branch that yields smallest |el|
    (or within FOV if provided).
    """
    n = np.asarray(plane_normal, dtype=np.float64)
    p0 = np.asarray(plane_point, dtype=np.float64)
    n = n / max(np.linalg.norm(n), eps)
    c = float(n @ p0)

    r = np.asarray(r_centers_m, dtype=np.float64)[:, None]  # [nr,1]
    az = np.asarray(az_centers_rad, dtype=np.float64)[None, :]  # [1,naz]

    # Set up plane, and solve for el
    # n·p = r*( n_x cos(el) sin(az) + n_y sin(el) - n_z cos(el) cos(az) )
    #      = r*( a*cos(el) + b*sin(el) )  where:
    a = n[0] * np.sin(az) - n[2] * np.cos(az)  # [1,naz]
    b = n[1]  # scalar
    M = np.sqrt(a * a + b * b)  # [1,naz]
    d = c / np.maximum(r, eps)  # [nr,1]
    arg = d / np.maximum(M, eps)  # [nr,naz]
    arg = np.clip(arg, -1.0, 1.0)

    gamma = np.arctan2(a, b)  # [1,naz]
    asin = np.arcsin(arg)  # [nr,naz] via broadcast

    # Two solutions for sin(el + gamma) = arg:
    el1 = asin - gamma
    el2 = (np.pi - asin) - gamma

    if el_fov_deg is not None:
        lo = -0.5 * np.deg2rad(el_fov_deg)
        hi = +0.5 * np.deg2rad(el_fov_deg)
        in1 = (el1 >= lo) & (el1 <= hi)
        in2 = (el2 >= lo) & (el2 <= hi)
        # prefer in-FOV solution; if both, pick smaller |el|;
        # if neither, pick smaller |el|
        choose1 = (
            (in1 & ~in2)
            | ((in1 & in2) & (np.abs(el1) <= np.abs(el2)))
            | ((~in1 & ~in2) & (np.abs(el1) <= np.abs(el2)))
        )
    else:
        # pick the one with smaller |el| (tilts are small, base elevations near 0)
        choose1 = np.abs(el1) <= np.abs(el2)

    el_base = np.where(choose1, el1, el2)
    return el_base


def dev_to_pointcloud(
    dev_rad,
    minR,
    maxR,
    binsR,
    *,
    beam_centers_deg,
    plane_normal,
    plane_point,
    el_fov_deg=None,
):
    dev = np.asarray(dev_rad, dtype=np.float64)
    binsA = int(len(beam_centers_deg))
    rC = get_range_centers(minR, maxR, binsR)
    assert dev.shape == (
        binsR,
        binsA,
    ), f"dev shape {dev.shape} expected {(binsR, binsA)}"

    azC_rad = np.deg2rad(np.asarray(beam_centers_deg, dtype=np.float64))  # [binsA]

    el_base = base_elevation_from_plane(
        plane_normal=plane_normal,
        plane_point=plane_point,
        r_centers_m=rC,
        az_centers_rad=azC_rad,
        el_fov_deg=el_fov_deg,
    )  # [binsR,binsA]

    el = el_base + dev
    P = spherical_points(rC[:, None], azC_rad[None, :], el)  # [binsR,binsA,3]
    return P.reshape(-1, 3)


def rotation_align_vectors(v_from, v_to, eps=1e-12):
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    a = a / max(np.linalg.norm(a), eps)
    b = b / max(np.linalg.norm(b), eps)

    v = np.cross(a, b)
    s = np.linalg.norm(v)
    c = float(np.dot(a, b))

    if s < 1e-10:
        if c > 0:
            return np.eye(3, dtype=np.float64)
        # 180 deg: choose any axis orthogonal to a
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(a[0]) > 0.9:
            axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = axis - a * np.dot(a, axis)
        axis = axis / max(np.linalg.norm(axis), eps)
        K = np.array(
            [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]],
            dtype=np.float64,
        )
        return np.eye(3) + 2.0 * (K @ K)  # c = -1 (180), s = 0

    axis = v / s
    K = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]],
        dtype=np.float64,
    )
    print(np.acos(c) * 180 / np.pi)
    R = np.eye(3) + K * s + (K @ K) * (1.0 - c)
    return R


def pointwise_metrics_cm(P_pred, P_gt, gt_plane_normal):
    Pp = np.asarray(P_pred, dtype=np.float64)
    Pg = np.asarray(P_gt, dtype=np.float64)
    assert Pp.shape == Pg.shape and Pp.shape[1] == 3
    n = np.asarray(gt_plane_normal, dtype=np.float64).reshape(3)
    n = n / (np.linalg.norm(n) + 1e-12)

    d_cm = 100.0 * np.linalg.norm(Pp - Pg, axis=1)
    mae = float(np.mean(np.abs(d_cm)))
    mse = float(np.mean(d_cm * d_cm))
    rmse = float(np.sqrt(mse))

    # signed displacement along normal (meters -> cm)
    d_norm_cm = 100.0 * np.dot(Pp - Pg, n)
    mae_norm = float(np.mean(np.abs(d_norm_cm)))
    mse_norm = float(np.mean(d_norm_cm * d_norm_cm))
    rmse_norm = float(np.sqrt(mse_norm))

    return {
        "mae_3d_cm": mae,
        "mse_3d_cm2": mse,
        "rmse_3d_cm": rmse,
        "mae_normal_cm": mae_norm,
        "mse_normal_cm2": mse_norm,
        "rmse_normal_cm": rmse_norm,
    }


def chamfer_distance_cm(Pa, Pb):
    """
    Symmetric Chamfer distance between two point clouds.
    Returns mean of nearest-neighbor distances (cm) both ways, plus RMS versions.
    """
    A = np.asarray(Pa, dtype=np.float64)
    B = np.asarray(Pb, dtype=np.float64)
    assert A.shape[1] == 3 and B.shape[1] == 3

    treeB = cKDTree(B)
    dA, _ = treeB.query(A, k=1)  # meters
    treeA = cKDTree(A)
    dB, _ = treeA.query(B, k=1)  # meters

    dA_cm = 100.0 * dA
    dB_cm = 100.0 * dB

    return {
        "chamfer_mean_cm": float(0.5 * (dA_cm.mean() + dB_cm.mean())),
        "chamfer_rmse_cm": float(
            np.sqrt(0.5 * ((dA_cm**2).mean() + (dB_cm**2).mean()))
        ),
        "a_to_b_mean_cm": float(dA_cm.mean()),
        "b_to_a_mean_cm": float(dB_cm.mean()),
    }


def aligned_3d_eval_cm(
    pred_dev_rad,
    gt_dev_rad,
    pred_plane_normal,
    pred_plane_point,
    gt_plane_normal,
    gt_plane_point,
    minR,
    maxR,
    binsR,
    *,
    beam_centers_deg,
    el_fov_deg=None,
    translation_mode="centroid",  # "centroid" or "plane_point"
):
    P_pred = dev_to_pointcloud(
        pred_dev_rad,
        minR,
        maxR,
        binsR,
        beam_centers_deg=beam_centers_deg,
        plane_normal=pred_plane_normal,
        plane_point=pred_plane_point,
        el_fov_deg=el_fov_deg,
    )
    P_gt = dev_to_pointcloud(
        gt_dev_rad,
        minR,
        maxR,
        binsR,
        beam_centers_deg=beam_centers_deg,
        plane_normal=gt_plane_normal,
        plane_point=gt_plane_point,
        el_fov_deg=el_fov_deg,
    )

    # 1) rotation: align pred normal -> gt normal
    R = rotation_align_vectors(pred_plane_normal, gt_plane_normal)

    P_pred_rot = (R @ P_pred.T).T

    # 2) translation: choose a principled one
    pred_p0 = np.asarray(pred_plane_point, dtype=np.float64).reshape(3)
    gt_p0 = np.asarray(gt_plane_point, dtype=np.float64).reshape(3)

    if translation_mode == "plane_point":
        # make rotated pred plane anchor coincide with gt plane anchor
        t = gt_p0 - (R @ pred_p0)
    elif translation_mode == "centroid":
        # least-squares optimal translation given pointwise correspondences
        t = np.mean(P_gt - P_pred_rot, axis=0)
    else:
        raise ValueError("translation_mode must be 'centroid' or 'plane_point'")

    # print("t:", t)
    P_pred_aligned = P_pred_rot + t[None, :]

    # metrics = pointwise_3d_metrics_cm(P_pred_aligned, P_gt)
    metrics = pointwise_metrics_cm(P_pred_aligned, P_gt, gt_plane_normal)
    metrics_chamfer = chamfer_distance_cm(P_pred_aligned, P_gt)
    return metrics, metrics_chamfer, P_pred_aligned, P_gt, R, t
