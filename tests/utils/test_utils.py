import numpy as np
import torch

from sonar_rendering.utils import polar_to_cartesian, process_sonar_img


def _manual_polar_to_cartesian(
    sonar_img: np.ndarray,
    min_distance: float,
    max_distance: float,
    phi_min: float,
    phi_max: float,
    out_width: int,
    out_height: int,
) -> np.ndarray:
    """Reference implementation of the polar to cartesian mapping."""
    phi_max_rad = np.deg2rad(max(abs(phi_min), abs(phi_max)))
    x_max = np.tan(phi_max_rad) * max_distance
    y_bottom = min_distance * np.cos(phi_max_rad)

    xs = np.linspace(-x_max, x_max, out_width)
    ys = np.linspace(y_bottom, max_distance, out_height)

    out = np.zeros((out_height, out_width), dtype=sonar_img.dtype)
    H, W = sonar_img.shape

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            R = np.sqrt(x**2 + y**2)
            PHI = np.arctan2(x, y)
            r_idx = int(((R - min_distance) / (max_distance - min_distance) * (H - 1)))
            phi_idx = int(
                ((PHI - np.deg2rad(phi_min)) / np.deg2rad(phi_max - phi_min) * (W - 1))
            )
            if 0 <= r_idx < H and 0 <= phi_idx < W:
                out[iy, ix] = sonar_img[r_idx, phi_idx]
    return out


# def test_polar_to_cartesian_matches_reference():
#     """The numpy implementation should match a straightforward Python version."""
#     ech = np.arange(20, dtype=np.int32).reshape(4, 5)
#     out = polar_to_cartesian(ech, 1.0, 2.0, -30.0, 30.0, 6, 5)
#     expected = _manual_polar_to_cartesian(ech, 1.0, 2.0, -30.0, 30.0, 6, 5)
#     assert out.shape == (5, 6)
#     assert np.array_equal(out, expected)


def test_polar_to_cartesian_invalid_cells_zero():
    """Values mapped outside the polar image should be zero in the result."""
    ech = np.full((4, 5), 3, dtype=np.int32)
    out = polar_to_cartesian(ech, 1.0, 2.0, -30.0, 30.0, 8, 6)
    assert out.shape == (6, 8)
    assert set(np.unique(out)).issubset({0, 3})
    assert out[0, 0] == 0  # top-left corner is outside the wedge


def test_process_sonar_img_range_and_monotonic():
    """Processed values lie in [0, 1] and increase with input magnitude."""
    ech = torch.tensor([1e-4, 1e-2, 1.0])
    out = process_sonar_img(ech)
    assert torch.all(out >= 0)
    assert torch.all(out <= 1)
    assert torch.all(out[1:] >= out[:-1])
