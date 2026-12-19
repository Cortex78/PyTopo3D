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
