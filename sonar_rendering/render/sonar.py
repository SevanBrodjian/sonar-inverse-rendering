from __future__ import annotations

import math

import torch

from sonar_rendering.core.geometry import _gaussian_bins_weights
from sonar_rendering.render.scene import Scene


def bin_centers_uniform(a, b, n):
    step = (b - a) / n
    return a + (torch.arange(n, dtype=torch.float32) + 0.5) * step


def elevation_centers_solid_angle(vmin, vmax, n, eps=1e-7):
    # Uniform in sin(V): u in (0,1) -> s = lerp(sin(vmin), sin(vmax), u) -> V = asin(s)
    s0, s1 = math.sin(vmin), math.sin(vmax)
    u = (torch.arange(n, dtype=torch.float32) + 0.5) / n
    s = s0 + (s1 - s0) * u
    s = torch.clamp(s, -1.0 + eps, 1.0 - eps)
    return torch.asin(s)


class BaseRenderer(torch.nn.Module):
    def __init__(
        self,
        scene: "Scene",
        *,
        soundspeed=1450.0,
        min_range=3.5,
        max_range=8.0,
        n_bins=482,
        n_az=48,
        n_el=None,  # default = 6xn_bins if None
        az_fov_deg=15.0,
        el_fov_deg=10.0,
        attenuation=0.0,
        beam_lefts=None,
        beam_rights=None,
        **kwargs,
    ):
        super().__init__()
        if n_el is None:
            n_el = n_bins * 6
        self.scene = scene
        self.soundspeed = soundspeed
        self.min_range = min_range
        self.t0 = min_range / soundspeed
        self.max_range = max_range
        self.t1 = max_range / soundspeed
        self.n_bins = n_bins
        self.n_az = n_az
        self.n_el = n_el
        self.vert_step_rad = math.radians(
            el_fov_deg / n_el
        )  # Deprecated due to sampling in solid angle!
        self.attenuation = attenuation
        # self.beam_widths = beam_rights - beam_lefts

        default_h_deg = bin_centers_uniform(-az_fov_deg / 2, az_fov_deg / 2, n_az)
        h = kwargs.get("beam_centers", default_h_deg)
        if h.numel() != n_az:
            raise ValueError(f"beam_centers must have length {n_az}, got {h.numel()}")

        # elevation: centers uniform in solid angle over [−el/2, +el/2]
        vmin = math.radians(-el_fov_deg / 2)
        vmax = math.radians(+el_fov_deg / 2)
        v = elevation_centers_solid_angle(vmin, vmax, n_el)

        H_deg, V = torch.broadcast_tensors(h[:, None], v[None, :])  # H still in deg
        H = torch.deg2rad(H_deg)
        dirs_polar = torch.stack((H, V), dim=-1)  # [n_az, n_el, 2] -> (H,V)
        self.register_buffer("ray_dirs", dirs_polar)

    def get_hits(self):
        """Not compatible with DensityField"""
        ray_o = torch.zeros(
            (*self.ray_dirs.shape[:-1], 3),
            dtype=self.ray_dirs.dtype,
            device=self.ray_dirs.device,
        )  # origin at (0,0,0)
        r_hit, refl = self.scene.first_hit(ray_o, self.ray_dirs)  # [az, el]
        # t_hit = r_hit / self.soundspeed
        return r_hit, refl


class GaussianSonarRenderer(BaseRenderer):
    """Differentiable renderer that splats echo using Gaussian weights."""

    def __init__(self, scene: "Scene", *, spread_bins: float = 1.0, **kwargs):
        super().__init__(scene, **kwargs)
        self.spread_bins = spread_bins

    def forward(self):
        r_hit, refl = self.get_hits()  # refl already includes Jacobian (R^2/μ) + BRDF

        # Soft in-range gate
        k = 500.0 / (self.max_range - self.min_range)
        in_range = torch.sigmoid(k * (r_hit - self.min_range)) * torch.sigmoid(
            k * (self.max_range - r_hit)
        )  # [n_az, n_el]

        # Gaussian weights over range bins
        weights = _gaussian_bins_weights(
            r_hit, self.n_bins, self.min_range, self.max_range, self.spread_bins
        )  # [n_az, n_el, n_bins]
        # Gate the weights (avoid double multiplying later)
        weights = weights * in_range.unsqueeze(-1)

        # Two-way spreading only (since Jacobian was upstream)
        intensity = refl / (r_hit**4)  # [n_az, n_el]

        # Absorption in intensity domain (α in nepers/m). If α is dB/m, convert before.
        if self.attenuation != 0.0:
            intensity = intensity * torch.exp(-2.0 * self.attenuation * r_hit)

        # (Optional) make output invariant to elevation sampling count:
        intensity = intensity / self.n_el

        # Splat and sum across elevation
        weighted = weights * intensity.unsqueeze(-1)  # [n_az, n_el, n_bins]
        echo = weighted.sum(dim=1).permute(1, 0)  # [n_bins, n_az]
        return echo

    def forward2(self):
        r_hit, refl = self.get_hits()
        k = 500.0 / (self.max_range - self.min_range)
        in_range = torch.sigmoid(k * (r_hit - self.min_range)) * torch.sigmoid(
            k * (self.max_range - r_hit)
        )

        weights = _gaussian_bins_weights(
            r_hit, self.n_bins, self.min_range, self.max_range, self.spread_bins
        )
        # weights = weights * in_range.unsqueeze(-1)

        intensity = refl * self.vert_step_rad
        if self.attenuation != 0.0:
            intensity = intensity * torch.exp(-self.attenuation * 2.0 * r_hit)
        dr = (self.max_range - self.min_range) / (self.n_bins - 1)
        intensity = intensity * in_range / dr

        weighted = weights * intensity.unsqueeze(-1)
        echo = weighted.sum(dim=1).permute(1, 0)
        return echo


class ExactSonarRenderer(BaseRenderer):
    """Non-differentiable renderer using nearest-bin accumulation."""

    def __init__(self, scene: "Scene", **kwargs):
        super().__init__(scene, **kwargs)

    def forward(self):
        with torch.no_grad():
            t_hit, refl = self.get_hits()
            eps = 1e-6
            in_range = (t_hit + eps >= self.t0) & (t_hit - eps <= self.t1)

            u = (t_hit - self.t0) / (self.t1 - self.t0) * (self.n_bins - 1)
            idx = torch.round(u).long().clamp(0, self.n_bins - 1)

            intensity = refl * self.vert_step_rad
            if self.attenuation != 0.0:
                intensity = intensity * torch.exp(
                    -self.attenuation * 2.0 * (t_hit * self.soundspeed)
                )

            az_idx = (
                torch.arange(self.n_az, device=t_hit.device)
                .unsqueeze(1)
                .expand_as(t_hit)
            )

            idx_f = idx.reshape(-1)
            az_f = az_idx.reshape(-1)
            weight_f = (intensity * in_range).reshape(-1)

            echo = torch.zeros(self.n_bins, self.n_az, device=t_hit.device)
            nz = weight_f.nonzero(as_tuple=True)[0]
            echo = echo.index_put_((idx_f[nz], az_f[nz]), weight_f[nz], accumulate=True)
            return echo


_registry = {
    "exact": ExactSonarRenderer,
    "gaussian": GaussianSonarRenderer,
}


def build_renderer(mode: str, **kwargs) -> BaseRenderer:
    try:
        cls = _registry[mode]
    except KeyError:
        raise ValueError(f"Unknown mode: {mode}")
    return cls(**kwargs)
