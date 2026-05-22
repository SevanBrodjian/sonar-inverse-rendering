from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Set, Tuple

import torch


class Coord(Enum):
    CARTESIAN = "cartesian"  # [..., 3], unit vectors
    POLAR = "polar"  # [..., 2], (az, el) in radians


class SceneObject(torch.nn.Module, ABC):
    """Abstract base class for renderable scene objects."""

    # By default, trace() expects POLAR.
    accepts: Set[Coord] = {Coord.POLAR}

    @abstractmethod
    def trace(
        self, ray_o: torch.Tensor, ray_d: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Trace rays against the object.

        Parameters
        ----------
        ray_o: torch.Tensor
            Ray origins with shape [..., 3].
        ray_d: torch.Tensor
            Ray directions with shape [..., 3].

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            A tuple ``(t, reflectivity, density)`` where ``t`` is the distance
            along each ray to the object's surface (``inf`` if no hit),
            ``reflectivity`` is the surface reflectivity coefficient and
            ``density`` is a volumetric density contribution along the ray.
        """
        raise NotImplementedError
