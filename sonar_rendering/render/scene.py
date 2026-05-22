from __future__ import annotations

from typing import List, Tuple

import torch

from sonar_rendering.render.objects.base import Coord, SceneObject


class Scene(torch.nn.Module):
    def __init__(
        self,
        objects: List[SceneObject],
        differentiable: bool = False,
        beta: float = 15.0,
    ):
        super().__init__()
        self.objects = torch.nn.ModuleList(objects)
        self.differentiable = differentiable
        self.beta = beta

    def first_hit(
        self, ro: torch.Tensor, rd_rad: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # collect per-object hit times, reflectivities and densities
        needs_cart = any(
            Coord.POLAR not in getattr(obj, "accepts", set()) for obj in self.objects
        )
        rd_vec = self._angles_to_dirs(rd_rad) if needs_cart else None

        r_list, refl_list = [], []
        for obj in self.objects:
            accepts = getattr(obj, "accepts", None)
            if accepts is None:
                raise ValueError(f"{obj.__class__.__name__} must declare .accepts")
            if Coord.POLAR in accepts:
                r, refl = obj.trace(ro, rd_rad)
            else:
                r, refl = obj.trace(ro, rd_vec)
            r_list.append(r)
            refl_list.append(refl)

        r_stack = torch.stack(r_list, dim=-1)  # [..., N]
        refl_stack = torch.stack(refl_list, dim=-1)  # [..., N]

        # NOTE: Objects return distances, not time of flight
        if self.differentiable:
            r_soft = -(1.0 / self.beta) * torch.logsumexp(-self.beta * r_stack, dim=-1)
            weights = torch.softmax(-self.beta * r_stack, dim=-1)
            all_inf = torch.isinf(r_stack).all(
                dim=-1, keepdim=True
            )  # Check if ray missed all objects in scene
            weights = torch.where(all_inf, torch.zeros_like(weights), weights)
            refl_soft = (weights * refl_stack).sum(dim=-1)
            return r_soft, refl_soft
        else:
            # hard minimum & hard reflectivity
            r_hard, idx = r_stack.min(dim=-1)  # t_hard: [...], idx: [...]
            refl_hard = refl_stack.gather(dim=-1, index=idx.unsqueeze(-1)).squeeze(-1)
            return r_hard, refl_hard

    @staticmethod
    def _angles_to_dirs(angles: torch.Tensor):
        if angles.shape[-1] != 2:
            raise ValueError(f"angles must be [...,2], got {angles.shape}")
        h, v = angles[..., 0], angles[..., 1]

        x = torch.cos(v) * torch.sin(h)
        y = torch.sin(v)
        z = -torch.cos(h) * torch.cos(v)
        d = torch.stack((x, y, z), dim=-1)
        # unit normalize (stable)
        return d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
