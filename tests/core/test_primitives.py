import torch
from torch.autograd import gradcheck

import sonar_rendering.core.primitives as P


def analytic_sphere_intersect(ro, rd, center, radius):
    oc = ro - center
    b = (oc * rd).sum(dim=-1)
    c = (oc * oc).sum(dim=-1) - radius * radius
    disc = b * b - c
    hit = disc > 0
    sqrt_d = torch.sqrt(torch.clamp(disc, min=0.0))
    t_raw = -b - sqrt_d
    valid = hit & (t_raw > 0)
    return torch.where(valid, t_raw, torch.full_like(t_raw, float("inf")))


def analytic_plane_intersect(ro, rd, normal, point):
    denom = (normal * rd).sum(dim=-1)
    eps = 1e-6
    parallel = denom.abs() < eps
    numer = ((point - ro) * normal).sum(dim=-1)
    t_raw = numer / denom
    valid = (~parallel) & (t_raw > 0)
    return torch.where(valid, t_raw, torch.full_like(t_raw, float("inf")))


def test_sphere_intersect_basic():
    """sphere_intersect returns 4.0 for a front hit and inf for a miss."""
    ro = torch.tensor([[0.0, 0.0, -5.0], [0.0, 0.0, 5.0]])
    rd = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    center = torch.tensor([0.0, 0.0, 0.0])
    out = P.sphere_intersect(ro, rd, center, 1.0)
    assert torch.allclose(out[0], torch.tensor(4.0))
    assert torch.isinf(out[1])


def test_plane_intersect_basic():
    """plane_intersect should handle front, back, and parallel rays."""
    ro = torch.tensor([[0.0, 0.0, -5.0], [0.0, 0.0, 5.0], [0.0, 0.0, -5.0]])
    rd = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    normal = torch.tensor([0.0, 0.0, 1.0])
    point = torch.tensor([0.0, 0.0, 0.0])
    out = P.plane_intersect(ro, rd, normal, point)
    assert torch.allclose(out[0], torch.tensor(5.0))
    assert torch.isinf(out[1])
    assert torch.isinf(out[2])


def test_diff_matches_exact():
    """Differentiable intersections should match analytic solutions."""
    ro = torch.tensor([[0.2, 0.1, -3.0]])
    rd = torch.tensor([[0.0, 0.0, 1.0]])
    center = torch.tensor([0.0, 0.0, 0.0])
    normal = torch.tensor([0.0, 0.0, 1.0])
    point = torch.tensor([0.0, 0.0, 0.0])

    t_exact_s = analytic_sphere_intersect(ro, rd, center, 1.0)
    t_diff_s = P.sphere_intersect_diff(ro, rd, center, 1.0, 500.0, 250.0, 50.0)
    assert torch.allclose(t_diff_s, t_exact_s, atol=1e-2)

    t_exact_p = analytic_plane_intersect(ro, rd, normal, point)
    t_diff_p = P.plane_intersect_diff(ro, rd, normal, point, 500.0, 250.0, 50.0)
    assert torch.allclose(t_diff_p, t_exact_p, atol=1e-2)


def test_gradcheck_sphere():
    """sphere_intersect should have a valid autograd gradient."""
    ro = torch.randn(5, 3, dtype=torch.double, requires_grad=True) * 0.1
    ro[..., 2] -= 2.0
    rd = (
        torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.double)
        .expand_as(ro)
        .clone()
        .requires_grad_()
    )
    center = torch.zeros(3, dtype=torch.double, requires_grad=True)
    params = (ro, rd, center, 1.0)
    assert gradcheck(P.sphere_intersect, params)


def test_gradcheck_plane():
    """plane_intersect should have a valid autograd gradient."""
    ro = torch.randn(6, 3, dtype=torch.double, requires_grad=True) * 0.1
    ro[..., 2] -= 1.0
    rd = (
        torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.double)
        .expand_as(ro)
        .clone()
        .requires_grad_()
    )
    normal = torch.tensor([0.0, 0.0, 1.0], dtype=torch.double, requires_grad=True)
    point = torch.zeros(3, dtype=torch.double, requires_grad=True)
    params = (ro, rd, normal, point)
    assert gradcheck(P.plane_intersect, params)


def test_gradcheck_sphere_diff():
    """sphere_intersect_diff should have a valid autograd gradient."""
    ro = torch.randn(4, 3, dtype=torch.double, requires_grad=True) * 0.1
    ro[..., 2] -= 2.0
    rd = (
        torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.double)
        .expand_as(ro)
        .clone()
        .requires_grad_()
    )
    center = torch.zeros(3, dtype=torch.double, requires_grad=True)
    params = (ro, rd, center, 1.0, 50.0, 500.0, 250.0)
    assert gradcheck(P.sphere_intersect_diff, params)


def test_gradcheck_plane_diff():
    """plane_intersect_diff should have a valid autograd gradient."""
    ro = torch.randn(4, 3, dtype=torch.double, requires_grad=True) * 0.1
    ro[..., 2] -= 1.0
    rd = (
        torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.double)
        .expand_as(ro)
        .clone()
        .requires_grad_()
    )
    normal = torch.tensor([0.0, 0.0, 1.0], dtype=torch.double, requires_grad=True)
    point = torch.zeros(3, dtype=torch.double, requires_grad=True)
    params = (ro, rd, normal, point, 50.0, 500.0, 250.0)
    assert gradcheck(P.plane_intersect_diff, params)
