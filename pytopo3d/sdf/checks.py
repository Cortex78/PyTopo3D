"""Mesh-free checks on fields and on optimized designs."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from pytopo3d.sdf.discretize import occupancy
from pytopo3d.sdf.frame import Frame


def eikonal(field, points, step, *, band=None) -> dict:
    """Statistics of |grad phi| by central differences of width 2 * step.

    A true signed distance gives 1 except on its medial ridges, where central
    differences straddle a crease and read low. band keeps only points with
    |phi| < band, the region where distance values matter for offsets.
    Values far from 1 there mean the field carries only a sign, which
    suffices for occupancy but not for distance arithmetic.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    step = float(step)
    if band is not None:
        points = points[np.abs(field(points)) < float(band)]
        if not len(points):
            raise ValueError("no point lies within the band")
    grad = np.empty_like(points)
    for axis in range(3):
        e = np.zeros(3)
        e[axis] = step
        grad[:, axis] = (field(points + e) - field(points - e)) / (2 * step)
    norm = np.linalg.norm(grad, axis=1)
    finite = np.isfinite(norm)
    norm = norm[finite]
    deviation = np.abs(norm - 1)
    return dict(
        points=int(finite.sum()),
        min=float(norm.min()),
        max=float(norm.max()),
        mean=float(norm.mean()),
        max_deviation=float(deviation.max()),
    )


def compare(a, b, points) -> dict:
    """Largest and root-mean-square difference of two fields at the same points."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    diff = np.asarray(a(points)) - np.asarray(b(points))
    finite = np.isfinite(diff)
    diff = diff[finite]
    return dict(points=int(finite.sum()), max=float(np.abs(diff).max()), rms=float(np.sqrt((diff**2).mean())))


def body_volume(field, frame: Frame, samples: int = 4) -> float:
    """World volume of field <= 0 inside the frame, by counting signs."""
    return float(occupancy(field, frame, samples).sum() * frame.cell_volume)


def topology(field, frame: Frame) -> dict:
    """Face-connected solid components and enclosed voids, sampled at cell centres.

    Voids are components of the exterior that do not reach the edge of the frame.
    """
    solid = np.stack([field(frame.centres_slab(k)) <= 0 for k in range(frame.counts[2])], axis=2)
    _, components = ndimage.label(solid)
    empty, regions = ndimage.label(~solid)
    edge = np.zeros_like(solid)
    edge[[0, -1], :, :] = edge[:, [0, -1], :] = edge[:, :, [0, -1]] = True
    open_regions = set(np.unique(empty[edge & ~solid])) - {0}
    return dict(components=int(components), enclosed_voids=int(regions - len(open_regions)))


def design_report(rho, discretization, info) -> dict:
    """Material volume in world units and its fraction of the design space."""
    alpha = discretization.occupancy
    material = float((alpha * rho).sum() * discretization.frame.cell_volume)
    design = discretization.design_volume
    return dict(
        material_volume=material,
        design_volume=design,
        volume_fraction=material / design,
        solver_volume_fraction=float(info["volume_fraction"]),
        units=discretization.frame.units,
    )
