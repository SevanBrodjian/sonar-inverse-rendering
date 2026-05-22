from __future__ import annotations

from typing import Set, Tuple

import torch

from sonar_rendering.core.primitives import (
    sphere_intersect,
    sphere_intersect_diff,
)
from sonar_rendering.render.objects.base import Coord, SceneObject


class Sphere(SceneObject):
    accepts: Set[Coord] = {Coord.CARTESIAN}

    def __init__(
        self,
        center: Tuple[float, float, float],
        radius: float,
        reflectivity: float = 1.0,
        differentiable: bool = False,
        trainable: bool = False,
        alpha: float = 500.0,  # sharpness for sigmoids
        beta: float = 15.0,  # sharpness for soft-min
        big: float = 10,  # fallback distance
        color: Tuple[float, float, float] = (0.5, 0.5, 0.75),
        spec_kappa=0,
        spec_sigma_deg=0,
    ):
        super().__init__()
        if trainable:
            assert (
                differentiable
            ), "Differentiable flag must be set if trainable flag is set."
        t = torch.tensor(center, dtype=torch.float32)
        if trainable:
            self.center = torch.nn.Parameter(t)
        else:
            self.register_buffer("center", t)
        self.radius = radius
        self.reflectivity = reflectivity
        self.differentiable = differentiable
        self.alpha = alpha
        self.beta = beta
        self.big = big
        self.color = color

    def trace(
        self, ro: torch.Tensor, rd: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.differentiable:
            t_smooth = sphere_intersect_diff(
                ro, rd, self.center, self.radius, self.alpha, self.beta, self.big
            )
        else:
            with torch.no_grad():
                t_smooth = sphere_intersect(ro, rd, self.center, self.radius)
        refl = torch.full_like(t_smooth, self.reflectivity)
        return t_smooth, refl
