from __future__ import annotations

from typing import Optional, Set, Tuple

import torch

from sonar_rendering.core.polar_seafloor import (
    first_hit_hard,
    first_hit_soft,
    first_hit_soft_flat,
    prepare_columns,
)
from sonar_rendering.render.objects.base import Coord, SceneObject


class PolarSeafloor(SceneObject):
    """2.5D seafloor represented as a heightmap over range/azimuth."""

    accepts: Set[Coord] = {Coord.POLAR}

    def __init__(
        self,
        heights: torch.Tensor,  # (nr, naz)
        *,
        reflectivity: Optional[torch.Tensor] = None,
        beam_centers: torch.Tensor,
        r_min: float,
        dr: float,
        differentiable: bool = False,
        flat_reflectivity: bool = False,
        trainable: bool = False,
        alpha: float = 500.0,
        beta: float = 15.0,
        big: float = 10.0,
        diffuse_exp: float = 1.0,
        spec_kappa: float = 0.2,
        spec_sigma_deg: float = 5.0,
        color: Tuple[float, float, float] = (0.5, 0.5, 0.75),
    ) -> None:
        super().__init__()
        if trainable:
            assert (
                differentiable
            ), "Differentiable flag must be set if trainable flag is set."

        assert (
            heights.shape[-1] == beam_centers.numel()
        ), f"beam_centers length {beam_centers.numel()} \
            != heights n_az {heights.shape[-1]}"
        self.register_buffer("beam_centers", beam_centers.float())

        if reflectivity is None:
            reflectivity = torch.ones_like(heights)
        if heights.shape != reflectivity.shape:
            raise ValueError(
                f"Shape mismatch: heights.shape={heights.shape}, "
                f"reflectivity.shape={reflectivity.shape}. "
                "Both must be identical."
            )

        h = heights.float()
        if trainable:
            self.heights = torch.nn.Parameter(h)
            self.reflectivity = torch.nn.Parameter(reflectivity.float())
        else:
            self.register_buffer("heights", h)
            self.register_buffer("reflectivity", reflectivity.float())

        self.r_min = r_min
        self.dr = dr
        self.nr = heights.shape[0]
        self.r_max = r_min + dr * heights.shape[0]

        self.differentiable = differentiable
        self.flat_reflectivity = flat_reflectivity
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.big = float(big)
        self.diffuse_exp = float(diffuse_exp)
        self.spec_kapp = float(spec_kappa)
        self.spec_sigma_deg = float(spec_sigma_deg)
        self.color = color

    @torch.no_grad()
    def _validate_ro(self, ro: torch.Tensor, rd: torch.Tensor) -> None:
        if ro.shape[-1] != 3:
            raise ValueError(f"ray_o must be [...,3], got {ro.shape}")
        if not torch.allclose(ro, torch.zeros_like(ro)):
            raise ValueError("PolarSeafloor assumes origin at (0,0,0)")
        if rd.shape[-1] != 2:
            raise ValueError(
                f"PolarSeafloor expects POLAR rays [...,2], got {rd.shape}"
            )

    def _r_values(self, device, dtype) -> torch.Tensor:
        # [nr]
        return self.r_min + self.dr * torch.arange(self.nr, device=device, dtype=dtype)

    def trace(self, ro: torch.Tensor, rd: torch.Tensor):
        """Cast rays against the polar heightfield.
        Inputs:
          ro: [n_az, n_el, 3] (all zeros)
          rd: [n_az, n_el, 2] (az, el) radians
        Returns:
          t: [n_az, n_el] (range along ray; +inf if no hit)
          refl: [n_az, n_el]
        """
        self._validate_ro(ro, rd)

        # Prepare columns for the given ray azimuths
        heights = self.heights
        reflect = self.reflectivity
        beam_centers = self.beam_centers

        heights_cols, reflect_cols, rd_el, rd_az = prepare_columns(
            heights, reflect, beam_centers, rd
        )  # shapes: [nr, n_az, n_el], [nr, n_az, n_el], [n_az, n_el], [n_az, n_el]
        # We drop az_idx since we are keeping our ray ordering consistent

        # Shared range vector
        r_vals = self._r_values(device=heights.device, dtype=heights.dtype)

        if self.differentiable:
            if self.flat_reflectivity:
                r, refl = first_hit_soft_flat(
                    heights_cols,
                    rd_el,
                    r_vals,
                    reflect_cols,
                    rd_az,
                    alpha=self.alpha,
                    r_overflow=self.r_max * 1.05,
                )
            else:
                r, refl = first_hit_soft(
                    heights_cols,
                    rd_el,
                    r_vals,
                    reflect_cols,
                    rd_az,
                    alpha=self.alpha,
                    r_overflow=self.r_max * 1.05,
                    diffuse_exp=self.diffuse_exp,
                    spec_kappa=self.spec_kapp,
                    spec_sigma_deg=self.spec_sigma_deg,
                )
        else:
            r, refl = first_hit_hard(
                heights_cols,
                rd_el,
                r_vals,
                reflect_cols,
                rd_az,
                diffuse_exp=self.diffuse_exp,
                spec_kappa=self.spec_kapp,
                spec_sigma_deg=self.spec_sigma_deg,
            )

        return r, refl
