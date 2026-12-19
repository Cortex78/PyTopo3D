"""Signed distance to the iso-surface of a density field, without a surface mesh."""

from __future__ import annotations

import numpy as np

from pytopo3d.sdf.fields import GridField
from pytopo3d.sdf.frame import Frame


def _fmm():
    try:
        import skfmm
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "Redistancing uses scikit-fmm. Install it with `pip install scikit-fmm` "
            "or `pip install pytopo3d[sdf]`."
        ) from exc
    return skfmm


def density_field(rho, frame: Frame) -> GridField:
    """The physical density [y, x, z] as a trilinear field sampled at cell centres."""
    rho = np.asarray(rho, dtype=float)
    if rho.shape != frame.shape:
        raise ValueError(f"density must have shape {frame.shape}")
    origin = np.asarray(frame.origin) + frame.pitch / 2
    return GridField(rho.transpose(1, 0, 2), origin, frame.pitch, outside=0.0, units=frame.units)


def distance_from_density(rho, frame: Frame, *, level: float = 0.5, padding: int = 2, order: int = 2):
    """Signed distance to the `level` iso-surface of the density, negative inside.

    The density is sampled at cell centres and padded with void, so the body
    closes at the edge of the lattice. scikit-fmm solves |grad phi| = 1 from the
    interface located by linear interpolation along the lattice lines, to
    second order by default. Returns a GridField in world units.
    """
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    if padding < 1:
        raise ValueError("padding must be at least one cell so the body closes")
    rho = np.asarray(rho, dtype=float)
    if rho.shape != frame.shape:
        raise ValueError(f"density must have shape {frame.shape}")
    if not np.isfinite(rho).all():
        raise ValueError("density must be finite")
    values = np.pad(rho.transpose(1, 0, 2), padding, constant_values=0.0)
    phi0 = level - values
    if not (phi0 < 0).any():
        raise ValueError(f"no density exceeds the level {level}")
    distance = _fmm().distance(phi0, dx=frame.pitch, order=order)
    distance = np.asarray(np.ma.filled(distance, np.nan), dtype=float)
    if not np.isfinite(distance).all():
        raise RuntimeError("fast marching left unreached samples")
    origin = np.asarray(frame.origin) + frame.pitch * (0.5 - padding)
    return GridField(distance, origin, frame.pitch, units=frame.units)


def redistance(field: GridField, *, order: int = 2) -> GridField:
    """Restore |grad phi| = 1 on a sampled field, keeping its zero level set."""
    if not (field.values < 0).any() or not (field.values > 0).any():
        raise ValueError("the field has no zero crossing to measure from")
    distance = _fmm().distance(field.values, dx=field.spacing, order=order)
    distance = np.asarray(np.ma.filled(distance, np.nan), dtype=float)
    if not np.isfinite(distance).all():
        raise RuntimeError("fast marching left unreached samples")
    return GridField(distance, field.origin, field.spacing, outside=field.outside, units=field.units)


def fill_masked(rho, fixed, *, iterations: int = 2000, tolerance: float = 1e-5):
    """Replace the values of `fixed` cells by a harmonic fill from the free cells.

    Cells the solver holds (kept solid, or excluded from the design space)
    carry mask values, 1 or 0, not design values. Their outline is a voxel
    staircase that survives any later interpolation. Here each fixed cell
    starts from its nearest free value and is relaxed by Jacobi sweeps of the
    discrete Laplace equation, with the free cells held as boundary values,
    so the field continues the design density smoothly through them. Arrays
    are in any one consistent axis order; edges are mirrored.
    """
    from scipy import ndimage

    rho = np.asarray(rho, dtype=float)
    fixed = np.asarray(fixed, dtype=bool)
    if fixed.shape != rho.shape:
        raise ValueError("fixed must have the density's shape")
    free = ~fixed
    if not free.any():
        raise ValueError("no free cell to fill from")
    if not fixed.any():
        return rho.copy()
    index = ndimage.distance_transform_edt(fixed, return_distances=False, return_indices=True)
    u = rho[tuple(index)]
    for _ in range(int(iterations)):
        p = np.pad(u, 1, mode="edge")
        mean = (p[:-2, 1:-1, 1:-1] + p[2:, 1:-1, 1:-1] + p[1:-1, :-2, 1:-1]
                + p[1:-1, 2:, 1:-1] + p[1:-1, 1:-1, :-2] + p[1:-1, 1:-1, 2:]) / 6.0
        change = float(np.abs(mean[fixed] - u[fixed]).max())
        u[fixed] = mean[fixed]
        if change < tolerance:
            break
    return u


def smooth_distance_from_density(rho, frame: Frame, *, fixed=None, level: float = 0.5,
                                 spacing: float | None = None, padding: int = 2, order: int = 2):
    """Signed distance to the `level` set of a quintic B-spline of the density.

    The trilinear field of distance_from_density is only C0 across cell faces,
    and solver-held cells print their voxel outline into it. Here the fixed
    cells ([y, x, z] boolean, as obstacle and solid masks) are first filled
    harmonically from the design cells, then the density is interpolated by a
    quintic B-spline (C4) onto a lattice of the given spacing (default a third
    of the pitch), and the level set of that spline is redistanced. Returns a
    GridField in world units, negative inside, padded with void.
    """
    from scipy import ndimage

    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    if padding < 1:
        raise ValueError("padding must be at least one cell so the body closes")
    rho = np.asarray(rho, dtype=float)
    if rho.shape != frame.shape:
        raise ValueError(f"density must have shape {frame.shape}")
    if not np.isfinite(rho).all():
        raise ValueError("density must be finite")
    h = float(frame.pitch)
    spacing = h / 3.0 if spacing is None else float(spacing)
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be finite and positive")
    values = rho if fixed is None else fill_masked(rho, fixed)
    values = np.pad(values.transpose(1, 0, 2), padding, constant_values=0.0)    # -> [x, y, z]
    coefficients = ndimage.spline_filter(values, order=5, mode="mirror")
    centre0 = np.asarray(frame.origin, dtype=float) + h * (0.5 - padding)       # world position of values[0, 0, 0]
    extent = h * (np.asarray(values.shape) - 1)
    n = np.floor(extent / spacing + 1e-9).astype(int) + 1
    axes = [np.arange(n[a]) * (spacing / h) for a in range(3)]                  # in cell units
    phi = np.empty(tuple(n), dtype=float)
    yy, zz = np.meshgrid(axes[1], axes[2], indexing="ij")
    for i, x in enumerate(axes[0]):
        coords = np.stack([np.full(yy.size, x), yy.ravel(), zz.ravel()])
        phi[i] = level - ndimage.map_coordinates(
            coefficients, coords, order=5, mode="mirror", prefilter=False).reshape(yy.shape)
    if not (phi < 0).any():
        raise ValueError(f"no density exceeds the level {level}")
    distance = _fmm().distance(phi, dx=spacing, order=order)
    distance = np.asarray(np.ma.filled(distance, np.nan), dtype=float)
    if not np.isfinite(distance).all():
        raise RuntimeError("fast marching left unreached samples")
    return GridField(distance, centre0, spacing, units=frame.units)
