"""Optimize a field-defined problem and return fields, in world units."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pytopo3d.core.optimizer import top3d
from pytopo3d.sdf.discretize import Discretization
from pytopo3d.sdf.fields import GridField, intersection, union
from pytopo3d.sdf.redistance import density_field, distance_from_density, smooth_distance_from_density


@dataclass
class Result:
    """Physical density [y, x, z], solver report and the frame they live on."""

    density: np.ndarray
    info: dict
    discretization: Discretization

    @property
    def frame(self):
        return self.discretization.frame

    def compliance(self, modulus: float) -> float:
        """Compliance F.u in force times length, for a solid modulus in force per area.

        The solver uses unit modulus on unit cubes. A cube of side h has
        stiffness proportional to E h, so F.u scales by 1 / (E h).
        """
        modulus = float(modulus)
        if not np.isfinite(modulus) or modulus <= 0:
            raise ValueError("modulus must be finite and positive")
        return float(self.info["compliance"]) / (modulus * self.frame.pitch)

    def density_field(self) -> GridField:
        return density_field(self.density, self.frame)

    def distance_field(self, *, level: float = 0.5, padding: int = 2, order: int = 2) -> GridField:
        """Signed distance to the density iso-surface, without the design space cut."""
        return distance_from_density(self.density, self.frame, level=level, padding=padding, order=order)

    def body(self, **kwargs):
        """The optimized body cut back to the original design space, as a field.

        Where material reaches the design boundary the exact input surface is
        kept, because the cut is a max with the original field, not a resample.
        """
        return intersection(self.distance_field(**kwargs), self.discretization.available)

    def smooth_distance_field(self, *, level: float = 0.5, spacing=None, padding: int = 2,
                              order: int = 2) -> GridField:
        """Distance to the level set of a quintic B-spline of the density.

        Cells the solver held (excluded or kept solid) are filled harmonically
        from the design cells first, so no voxel mask reaches the surface.
        """
        d = self.discretization
        fixed = d.obstacle_mask if d.solid_mask is None else (d.obstacle_mask | d.solid_mask)
        return smooth_distance_from_density(self.density, self.frame, fixed=fixed, level=level,
                                            spacing=spacing, padding=padding, order=order)

    def smooth_body(self, distance=None, **kwargs):
        """The smooth optimized body cut to the design space, joined to the exact kept-in bodies.

        The kept-in regions enter through their own input fields, not through
        their cells, so rings and seats keep their exact surfaces.
        """
        d = self.discretization
        if distance is None:
            distance = self.smooth_distance_field(**kwargs)
        body = intersection(distance, d.available)
        if d.kept is not None:
            body = union(body, intersection(d.kept, d.available))
        return body


def solve(
    discretization: Discretization,
    volfrac: float,
    filter_radius: float,
    *,
    penal: float = 3.0,
    **options,
) -> Result:
    """Run top3d on a discretization. filter_radius is a world length."""
    for key in ("nelx", "nely", "nelz", "obstacle_mask", "force_field", "support_mask",
                "solid_mask", "occupancy", "rmin", "return_info"):
        if key in options:
            raise ValueError(f"{key} is set by the discretization")
    rho, info = top3d(
        volfrac=volfrac,
        penal=penal,
        rmin=discretization.rmin(filter_radius),
        disp_thres=0.5,
        return_info=True,
        **discretization.top3d_kwargs(),
        **options,
    )
    info["frame"] = discretization.frame.to_dict()
    return Result(rho, info, discretization)
