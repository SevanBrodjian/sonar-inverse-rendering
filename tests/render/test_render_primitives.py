import pytest
import torch

import sonar_rendering.core.primitives as P
from sonar_rendering import Plane, Sphere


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


def test_sphere_intersect_nondiff_matches_analytic():
    """Exact sphere intersection should match analytic solution."""
    sphere = Sphere(center=(0.0, 0.0, 0.0), radius=1.0, reflectivity=0.5)
    ro = torch.tensor([[0.0, 0.0, -5.0], [0.0, 0.0, 5.0]])
    rd = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    t, r = sphere.trace(ro, rd)
    expected = analytic_sphere_intersect(ro, rd, sphere.center, sphere.radius)
    assert torch.allclose(t, expected)
    assert torch.allclose(r, torch.full_like(r, 0.5))


def test_plane_intersect_nondiff_matches_analytic():
    """Non-differentiable plane intersection should equal analytic version."""
    plane = Plane(normal=(0.0, 0.0, 1.0), point=(0.0, 0.0, 0.0), reflectivity=0.8)
    ro = torch.tensor([[0.0, 0.0, -5.0], [0.0, 0.0, 5.0], [0.0, 0.0, -5.0]])
    rd = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    t, r = plane.trace(ro, rd)
    expected = analytic_plane_intersect(ro, rd, plane.normal, plane.point)
    assert torch.allclose(t, expected)
    assert torch.allclose(r, torch.full_like(r, 0.8))


def test_sphere_intersect_differentiable():
    """Differentiable sphere intersection matches analytic and is gradable."""
    sphere = Sphere(
        center=(0.0, 0.0, 0.0), radius=1.0, reflectivity=1.0, differentiable=True
    )
    ro = torch.tensor([[0.0, 0.0, -5.0]], requires_grad=True)
    rd = torch.tensor([[0.0, 0.0, 1.0]], requires_grad=True)
    t, r = sphere.trace(ro, rd)
    expected = P.sphere_intersect_diff(
        ro, rd, sphere.center, sphere.radius, 500.0, 250.0, 50.0
    )
    assert torch.allclose(t, expected)
    t.sum().backward()
    assert ro.grad is not None and rd.grad is not None
    assert torch.allclose(r, torch.ones_like(r))


def test_plane_intersect_differentiable():
    """Differentiable plane intersection matches analytic and supports grads."""
    plane = Plane(
        normal=(0.0, 0.0, 1.0),
        point=(0.0, 0.0, 0.0),
        reflectivity=0.3,
        differentiable=True,
    )
    ro = torch.tensor([[0.0, 0.0, -5.0]], requires_grad=True)
    rd = torch.tensor([[0.0, 0.0, 1.0]], requires_grad=True)
    t, r = plane.trace(ro, rd)
    expected = P.plane_intersect_diff(
        ro, rd, plane.normal, plane.point, 500.0, 250.0, 50.0
    )
    assert torch.allclose(t, expected)
    t.sum().backward()
    assert ro.grad is not None and rd.grad is not None
    assert torch.allclose(r, torch.full_like(r, 0.3))


def test_plane_normal_is_unit():
    """The plane normal should be normalized on initialization."""
    plane = Plane(normal=(0.0, 0.0, 2.0), point=(0.0, 0.0, 0.0))
    norm = plane.normal.norm().item()
    assert pytest.approx(norm, rel=1e-6) == 1.0


def test_trainable_requires_differentiable():
    """Using a trainable primitive without differentiable flag should fail."""
    with pytest.raises(AssertionError):
        Sphere(center=(0.0, 0.0, 0.0), radius=1.0, trainable=True)


def test_trainable_sphere_moves_toward_target():
    """A trainable sphere should move closer to a target under SGD steps."""
    target = torch.tensor([0.2, -0.3, 2.0])
    radius = 0.5
    start = target + torch.tensor([-0.1, -0.05, -0.1])
    sphere = Sphere(
        center=tuple(start.tolist()), radius=radius, differentiable=True, trainable=True
    )

    ro = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rd = target - ro
    rd = rd / rd.norm(dim=-1, keepdim=True)
    optimizer = torch.optim.SGD(sphere.parameters(), lr=0.1)

    with torch.no_grad():
        before = sphere.center.clone()
    t_gt = analytic_sphere_intersect(ro, rd, target, radius)

    for _ in range(30):
        optimizer.zero_grad()
        t_pred, _ = sphere.trace(ro, rd)
        loss = ((t_pred - t_gt) ** 2).mean()
        loss.backward()
        optimizer.step()

    after = sphere.center.detach()
    assert torch.norm(after - target) < torch.norm(before - target)
