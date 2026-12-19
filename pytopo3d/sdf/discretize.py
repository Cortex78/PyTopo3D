"""Turn signed distance fields into the solver's occupancy, masks and forces.

Nothing here builds a surface mesh. Every quantity is a field evaluated at
points of the analysis lattice: cell centres or the midpoints of a
samples^3 rule inside each cell.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from typing import Callable, Optional, Sequence

import numpy as np

from pytopo3d.sdf.fields import complement, intersection, union
from pytopo3d.sdf.frame import Frame


def occupancy(field, frame: Frame, samples: int = 4) -> np.ndarray:
    """Fraction of each cell where field <= 0, by counting signs on a samples^3 rule.

    The sign count needs no distance property. On a planar cut the per-cell
    error is at most the fraction of subcells crossed by the plane.
    Returns a float array [y, x, z].
    """
    offsets = frame.offsets(samples)
    ny, nx, nz = frame.shape
    alpha = np.empty((ny, nx, nz))
    for k in range(nz):
        points = frame.centres_slab(k)[:, :, None, :] + offsets[None, None, :, :]
        values = np.asarray(field(points))
        if values.shape != points.shape[:-1]:
            raise ValueError("a field must return one value per point")
        if np.isnan(values).any():
            raise ValueError("field returned NaN")
        alpha[:, :, k] = (values <= 0).mean(axis=-1)
    return alpha


def integrate(vector_field, inside, frame: Frame, samples: int = 4) -> np.ndarray:
    """Integrate a force density over the material part of each cell.

    vector_field maps points (..., 3) to force per unit volume (..., 3).
    inside is the field of the available material. Returns forces [y, x, z, 3].
    """
    offsets = frame.offsets(samples)
    weight = frame.cell_volume / len(offsets)
    ny, nx, nz = frame.shape
    forces = np.zeros((ny, nx, nz, 3))
    for k in range(nz):
        points = frame.centres_slab(k)[:, :, None, :] + offsets[None, None, :, :]
        density = np.asarray(vector_field(points), dtype=float)
        if density.shape != points.shape:
            raise ValueError("a force density must return a vector per point")
        material = np.asarray(inside(points)) <= 0
        forces[:, :, k] = weight * (density * material[..., None]).sum(axis=-2)
    if not np.isfinite(forces).all():
        raise ValueError("force density integrated to a non-finite value")
    return forces


@dataclass(frozen=True)
class Load:
    """A total force [Fx, Fy, Fz] spread over a region, weighted by material volume."""

    region: Callable
    force: Sequence[float]


@dataclass(frozen=True)
class LoadDensity:
    """A force per unit volume, integrated over the available material."""

    density: Callable


@dataclass
class Discretization:
    """The solver inputs implied by a set of fields on one frame."""

    frame: Frame
    occupancy: np.ndarray
    obstacle_mask: np.ndarray
    support_mask: np.ndarray
    force_field: np.ndarray
    solid_mask: Optional[np.ndarray]
    samples: int
    available: Callable = dataclass_field(repr=False)
    kept: Optional[Callable] = dataclass_field(default=None, repr=False)

    @property
    def design_volume(self) -> float:
        """Available world volume, sum of occupancy times the cell volume."""
        return float(self.occupancy.sum() * self.frame.cell_volume)

    def rmin(self, radius: float) -> float:
        """Filter radius in cells for a radius given in world length."""
        radius = float(radius)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("filter radius must be finite and positive")
        return radius / self.frame.pitch

    def top3d_kwargs(self) -> dict:
        nx, ny, nz = self.frame.counts
        return dict(
            nelx=nx, nely=ny, nelz=nz,
            obstacle_mask=self.obstacle_mask,
            force_field=self.force_field,
            support_mask=self.support_mask,
            solid_mask=self.solid_mask,
            occupancy=self.occupancy,
        )


def discretize(
    frame: Frame,
    design,
    *,
    supports: Sequence[Callable],
    loads: Sequence,
    keep_out: Sequence[Callable] = (),
    keep_in: Sequence[Callable] = (),
    samples: int = 4,
    floor: float = 1e-3,
) -> Discretization:
    """Sample every region of a problem on the frame.

    design is the design space. keep_out bodies are removed from it; keep_in
    bodies are reserved at full density (any cell they touch). A support fixes
    every cell it touches that holds material. A Load spreads its total force over
    the material it covers, in proportion to that material volume. Cells
    whose material fraction is below floor become void and are excluded.
    """
    if not supports:
        raise ValueError("give at least one support region")
    if not loads:
        raise ValueError("give at least one load")
    if not 0 < floor < 1:
        raise ValueError("floor must be in (0, 1)")

    available = intersection(design, complement(union(*keep_out))) if keep_out else design
    alpha = occupancy(available, frame, samples)
    excluded = alpha < floor
    alpha = np.where(excluded, 0.0, alpha)
    if excluded.all():
        raise ValueError("the design space covers no cell above the occupancy floor")

    support = np.zeros(frame.shape, dtype=bool)
    for region in supports:
        touched = (occupancy(region, frame, samples) > 0) & ~excluded
        if not touched.any():
            raise ValueError("a support region touches no available material")
        support |= touched

    forces = np.zeros(frame.shape + (3,))
    for load in loads:
        if isinstance(load, LoadDensity):
            part = integrate(load.density, available, frame, samples)
            part[excluded] = 0.0
            if not np.any(part):
                raise ValueError("a force density integrates to zero on the design space")
            forces += part
        elif isinstance(load, Load):
            total = np.asarray(load.force, dtype=float)
            if total.shape != (3,) or not np.isfinite(total).all() or not np.any(total):
                raise ValueError("a load needs a finite, nonzero force [Fx, Fy, Fz]")
            weight = occupancy(intersection(load.region, available), frame, samples)
            weight[excluded] = 0.0
            if not weight.any():
                raise ValueError("a load region covers no available material")
            forces += (weight / weight.sum())[..., None] * total
        else:
            raise TypeError("loads must be Load or LoadDensity")

    solid = None
    if keep_in:
        solid = (occupancy(union(*keep_in), frame, samples) > 0) & ~excluded
        if not solid.any():
            solid = None
    return Discretization(
        frame=frame,
        occupancy=alpha,
        obstacle_mask=excluded,
        support_mask=support,
        force_field=forces,
        solid_mask=solid,
        samples=samples,
        available=available,
        kept=union(*keep_in) if keep_in else None,
    )
