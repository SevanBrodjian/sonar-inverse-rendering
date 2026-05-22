from __future__ import annotations

from typing import Set, Tuple

import torch

from sonar_rendering.core.geometry import _safe_norm
from sonar_rendering.core.primitives import (
    plane_intersect,
    plane_intersect_diff,
)
from sonar_rendering.render.objects.base import Coord, SceneObject


class Plane(SceneObject):
    accepts: Set[Coord] = {Coord.CARTESIAN}

    def __init__(
        self,
        normal: Tuple[float, float, float],
        point: Tuple[float, float, float],
        differentiable: bool = False,
        reflectivity: float = 1.0,
        alpha: float = 500.0,
        beta: float = 15.0,
        big: float = 10.0,
        color: Tuple[float, float, float] = (0.75, 0.5, 0.5),
    ):
        super().__init__()
        n = torch.tensor(normal, dtype=torch.float32)
        self.register_buffer("normal", n / _safe_norm(n))
        self.register_buffer("point", torch.tensor(point, dtype=torch.float32))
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
            t_smooth = plane_intersect_diff(
                ro, rd, self.normal, self.point, self.alpha, self.beta, self.big
            )
        else:
            with torch.no_grad():
                t_smooth = plane_intersect(ro, rd, self.normal, self.point)
        refl = torch.full_like(t_smooth, self.reflectivity)
        return t_smooth, refl
