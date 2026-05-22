import torch

from sonar_rendering import Plane, Scene, Sphere, build_renderer


class DummyScene(torch.nn.Module):
    """A scene that returns fixed hit times and reflectivity for all rays."""

    def __init__(self, t_hit: float = 4.0, refl: float = 1.0):
        super().__init__()
        self.t_hit = t_hit
        self.refl = refl

    def first_hit(self, ro: torch.Tensor, rd: torch.Tensor):
        shape = ro[..., 0]
        t = torch.full_like(shape, self.t_hit)
        r = torch.full_like(shape, self.refl)
        return t, r


# def test_angles_to_dirs_basic():
#     """(0,0) should map to -Z, (90,0) to +X, and (0,90) to +Y unit directions."""
#     out = BaseRenderer._angles_to_dirs(torch.tensor(0.0), torch.tensor(0.0))
#     assert torch.allclose(out, torch.tensor([0.0, 0.0, -1.0]), atol=1e-6)
#     out = BaseRenderer._angles_to_dirs(torch.tensor(90.0), torch.tensor(0.0))
#     assert torch.allclose(out, torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)
#     out = BaseRenderer._angles_to_dirs(torch.tensor(0.0), torch.tensor(90.0))
#     assert torch.allclose(out, torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)


# def test_angles_to_dirs_shape_and_norm():
#     """Output directions should be normalized and match input shape."""
#     h = torch.tensor([[0.0, 30.0], [60.0, -30.0]])
#     v = torch.zeros_like(h)
#     d = BaseRenderer._angles_to_dirs(h, v)
#     assert d.shape == (2, 2, 3)
#     norms = d.norm(dim=-1)
#     assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


def test_forward_basic_plane():
    """Forward pass on a simple plane should return an echo image."""
    plane = Plane(normal=(0.0, 0.0, 1.0), point=(0.0, 0.0, -5.0))
    scene = Scene([plane], differentiable=False)
    renderer = build_renderer(
        mode="exact",
        scene=scene,
        soundspeed=1.0,
        n_bins=10,
        n_az=3,
        n_el=3,
        min_range=0.0,
        max_range=10.0,
    )
    echo = renderer()
    assert echo.shape == (10, 3)
    assert torch.sum(echo) > 0


def test_gradients_flow_through_renderer():
    """Gradients of the echo should flow back to a sphere's center."""
    sphere = Sphere(
        center=(0.0, 0.0, -5.0), radius=0.5, differentiable=True, trainable=True
    )
    scene = Scene([sphere], differentiable=True)
    renderer = build_renderer(
        "gaussian", scene=scene, soundspeed=1.0, n_bins=5, n_az=2, n_el=2
    )
    echo = renderer()
    loss = echo.sum()
    loss.backward()
    assert sphere.center.grad is not None


def test_various_parameter_configs():
    """Renderer should instantiate and run with several parameter choices."""
    dummy = DummyScene()
    for params in [
        {"n_bins": 6, "n_az": 2, "n_el": 4},
        {"n_bins": 4, "n_az": 1, "n_el": 3, "attenuation": 0.5},
    ]:
        renderer = build_renderer(
            "exact", scene=dummy, soundspeed=1.0, min_range=0.0, max_range=8.0, **params
        )
        out = renderer()
        assert out.shape == (params["n_bins"], params["n_az"]) or out.shape == (
            params["n_bins"],
            params["n_az"],
        )


def test_sphere_moves_toward_target_via_renderer():
    """A trainable sphere should move closer to a target when optimizing echo."""
    target = torch.tensor([0.2, -0.3, -5.0])
    radius = 0.5
    start = target + torch.tensor([-0.1, -0.05, -0.1])

    gt_sphere = Sphere(
        center=tuple(target.tolist()), radius=radius, differentiable=True
    )
    gt_scene = Scene([gt_sphere], differentiable=True)
    renderer_gt = build_renderer(
        mode="gaussian",
        scene=gt_scene,
        soundspeed=1.0,
        n_bins=6,
        n_az=3,
        n_el=3,
        min_range=0.0,
        max_range=8.0,
    )
    target_render = renderer_gt()

    train_sphere = Sphere(
        center=tuple(start.tolist()),
        radius=radius,
        differentiable=True,
        trainable=True,
    )
    train_scene = Scene([train_sphere], differentiable=True)
    renderer = build_renderer(
        mode="gaussian",
        scene=train_scene,
        soundspeed=1.0,
        n_bins=6,
        n_az=3,
        n_el=3,
        min_range=0.0,
        max_range=8.0,
    )

    optim = torch.optim.SGD(train_scene.parameters(), lr=1.0)
    with torch.no_grad():
        before = train_sphere.center.clone()

    for _ in range(30):
        optim.zero_grad()
        pred = renderer()
        loss = ((pred - target_render) ** 2).mean()
        loss.backward()
        optim.step()

    after = train_sphere.center.detach()
    assert torch.norm(after - target) < torch.norm(before - target)
