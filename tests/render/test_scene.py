# def analytic_sphere_intersect(ro, rd, center, radius):
#     oc = ro - center
#     b = (oc * rd).sum(dim=-1)
#     c = (oc * oc).sum(dim=-1) - radius * radius
#     disc = b * b - c
#     hit = disc > 0
#     sqrt_d = torch.sqrt(torch.clamp(disc, min=0.0))
#     t_raw = -b - sqrt_d
#     valid = hit & (t_raw > 0)
#     return torch.where(valid, t_raw, torch.full_like(t_raw, float("inf")))


# def test_ray_hits_closer_sphere():
#     """Ray cast through two inline spheres should hit the nearer one."""
#     s1 = Sphere((0.0, 0.0, 5.0), 1.0, reflectivity=0.3)
#     s2 = Sphere((0.0, 0.0, 8.0), 1.0, reflectivity=0.9)
#     scene = Scene([s1, s2], differentiable=False)

#     ro = torch.tensor([[0.0, 0.0, 0.0]])
#     rd = torch.tensor([[0.0, 0.0, 1.0]])
#     t, refl = scene.first_hit(ro, rd)

#     assert t.shape == (1,)
#     assert torch.allclose(t, torch.tensor([4.0]))
#     assert torch.allclose(refl, torch.tensor([0.3]))


# def test_softmin_approximates_minimum():
#     """Large beta should make soft-min behave like a hard minimum."""
#     s1 = Sphere((0.0, 0.0, 5.0), 1.0, reflectivity=0.3, differentiable=True)
#     s2 = Sphere((0.0, 0.0, 8.0), 1.0, reflectivity=0.9, differentiable=True)
#     scene_soft = Scene([s1, s2], differentiable=True, beta=80.0)

#     ro = torch.tensor([[0.0, 0.0, 0.0]])
#     rd = torch.tensor([[0.0, 0.0, 1.0]])
#     t_soft, refl_soft = scene_soft.first_hit(ro, rd)

#     s1_h = Sphere((0.0, 0.0, 5.0), 1.0, reflectivity=0.3)
#     s2_h = Sphere((0.0, 0.0, 8.0), 1.0, reflectivity=0.9)
#     scene_hard = Scene([s1_h, s2_h], differentiable=False)
#     t_hard, refl_hard = scene_hard.first_hit(ro, rd)

#     assert torch.allclose(t_soft, t_hard, atol=1e-2)
#     assert torch.allclose(refl_soft, refl_hard, atol=1e-2)


# def test_gradients_flow_through_scene():
#     """first_hit should provide gradients for differentiable objects."""
#     s = Sphere((0.0, 0.0, 5.0), 1.0, differentiable=True, trainable=True)
#     scene = Scene([s], differentiable=True)

#     ro = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
#     rd = torch.tensor([[0.0, 0.0, 1.0]])
#     t, _ = scene.first_hit(ro, rd)
#     t.sum().backward()

#     assert ro.grad is not None and torch.isfinite(ro.grad).all()
#     assert s.center.grad is not None and torch.isfinite(s.center.grad).all()


# def test_sphere_moves_toward_target():
#     """Optimization using scene.first_hit should move sphere toward target."""
#     target = torch.tensor([0.2, -0.3, 2.0])
#     radius = 0.5
#     start = target + torch.tensor([-0.1, -0.05, -0.1])
#     sphere = Sphere(
#         center=tuple(start.tolist()),
#         radius=radius,
#         differentiable=True,
#         trainable=True,
#     )
#     scene = Scene([sphere], differentiable=True)

#     ro = torch.tensor(
#         [
#             [0.0, 0.0, 0.0],
#             [1.0, 0.0, 0.0],
#             [0.0, 1.0, 0.0],
#             [-1.0, 0.0, 0.0],
#             [0.0, -1.0, 0.0],
#             [0.0, 0.0, 1.0],
#         ]
#     )
#     rd = target - ro
#     rd = rd / rd.norm(dim=-1, keepdim=True)
#     optimizer = torch.optim.SGD(scene.parameters(), lr=0.1)

#     with torch.no_grad():
#         before = sphere.center.clone()
#     t_gt = analytic_sphere_intersect(ro, rd, target, radius)

#     for _ in range(50):
#         optimizer.zero_grad()
#         t_pred, _ = scene.first_hit(ro, rd)
#         loss = ((t_pred - t_gt) ** 2).mean()
#         loss.backward()
#         optimizer.step()

#     after = sphere.center.detach()
#     assert torch.norm(after - target) < torch.norm(before - target)
#     assert torch.all(torch.abs(after - target) < torch.abs(before - target))


# def test_voxel_density_accumulates():
#     """VoxelField densities should sum across objects."""
#     s = Sphere((0.0, 0.0, 5.0), 1.0, reflectivity=0.5)
#     v1 = VoxelField(density=0.2)
#     v2 = VoxelField(density=0.3)
#     scene = Scene([s, v1, v2], differentiable=False)

#     ro = torch.tensor([[0.0, 0.0, 0.0]])
#     rd = torch.tensor([[0.0, 0.0, 1.0]])
#     t, refl, dens = scene.first_hit(ro, rd)

#     assert torch.allclose(t, torch.tensor([4.0]))
#     assert torch.allclose(refl, torch.tensor([0.5]))
#     assert torch.allclose(dens, torch.tensor([0.5]))
