"""Signed distance fields: analytic primitives, Boolean composition and sampled grids.

A field is any callable taking world points of shape (..., 3) in (x, y, z)
order and returning values of shape (...). Negative values lie inside.
Union and intersection by min and max keep a true distance only outside and
inside respectively; check |grad| with `pytopo3d.sdf.checks.eikonal` before
relying on distance values rather than signs.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates


def _points(p):
    p = np.asarray(p, dtype=float)
    if p.shape[-1] != 3:
        raise ValueError("points need a last axis of length 3 (x, y, z)")
    return p


def _vector(v, name):
    v = np.asarray(v, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"{name} needs three finite components")
    return v


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def sphere(centre, radius):
    """Exact distance to a sphere."""
    c, r = _vector(centre, "centre"), _positive(radius, "radius")
    return lambda p: np.linalg.norm(_points(p) - c, axis=-1) - r


def box(lower, upper):
    """Exact distance to an axis-aligned box."""
    lo, hi = _vector(lower, "lower"), _vector(upper, "upper")
    if not np.all(hi > lo):
        raise ValueError("box needs upper > lower on every axis")
    c, half = (lo + hi) / 2, (hi - lo) / 2

    def field(p):
        q = np.abs(_points(p) - c) - half
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        return outside + np.minimum(q.max(axis=-1), 0.0)

    return field


def cylinder(centre, axis, radius, length):
    """Exact distance to a capped cylinder of the given axis, radius and length."""
    c, r = _vector(centre, "centre"), _positive(radius, "radius")
    half = _positive(length, "length") / 2
    a = _vector(axis, "axis")
    norm = np.linalg.norm(a)
    if norm == 0:
        raise ValueError("axis must be nonzero")
    a = a / norm

    def field(p):
        d = _points(p) - c
        axial = d @ a
        radial = np.linalg.norm(d - axial[..., None] * a, axis=-1)
        q = np.stack([radial - r, np.abs(axial) - half], axis=-1)
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)

    return field


def half_space(point, normal):
    """Exact distance to the half space behind a plane, the normal pointing outwards."""
    o, n = _vector(point, "point"), _vector(normal, "normal")
    length = np.linalg.norm(n)
    if length == 0:
        raise ValueError("normal must be nonzero")
    n = n / length
    return lambda p: (_points(p) - o) @ n


def union(*fields):
    if not fields:
        raise ValueError("union needs at least one field")
    return lambda p: np.minimum.reduce([f(p) for f in fields])


def intersection(*fields):
    if not fields:
        raise ValueError("intersection needs at least one field")
    return lambda p: np.maximum.reduce([f(p) for f in fields])


def difference(base, *removed):
    """base minus every removed body."""
    if not removed:
        return base
    cut = union(*removed)
    return lambda p: np.maximum(base(p), -cut(p))


def complement(field):
    return lambda p: -field(p)


def offset(field, distance):
    """Grow a body by distance (shrink when negative). Exact only for true distances."""
    distance = float(distance)
    return lambda p: field(p) - distance


def translate(field, shift):
    s = _vector(shift, "shift")
    return lambda p: field(_points(p) - s)


class GridField:
    """Trilinear field sampled on a regular lattice.

    values is indexed [ix, iy, iz] in public (x, y, z) order. Sample
    (i, j, k) lies at origin + spacing * (i, j, k). Points outside the sampled
    box receive `outside`, which is +inf by default (exterior).
    """

    def __init__(self, values, origin, spacing, *, outside=np.inf, units="mm"):
        values = np.asarray(values, dtype=float)
        if values.ndim != 3 or min(values.shape) < 2:
            raise ValueError("values need three axes with at least two samples each")
        if not np.isfinite(values).all():
            raise ValueError("sampled values must be finite")
        self.values = values
        self.origin = _vector(origin, "origin")
        self.spacing = _positive(spacing, "spacing")
        self.outside = float(outside)
        self.units = units

    @property
    def upper(self):
        return self.origin + self.spacing * (np.asarray(self.values.shape) - 1)

    def positions(self):
        """World position of every sample, shape [ix, iy, iz, 3]."""
        axes = [self.origin[i] + self.spacing * np.arange(n) for i, n in enumerate(self.values.shape)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

    def __call__(self, p):
        p = _points(p)
        index = (p - self.origin) / self.spacing
        limit = np.asarray(self.values.shape) - 1
        # Tolerate rounding at the last sample, then evaluate strictly inside.
        eps = 1e-9 * np.maximum(1.0, limit)
        inside = np.all((index >= -eps) & (index <= limit + eps), axis=-1)
        out = np.full(p.shape[:-1], self.outside)
        if inside.any():
            coords = np.clip(index[inside], 0, limit).T
            out[inside] = map_coordinates(self.values, coords, order=1, mode="nearest")
        return out


def sample(field, frame):
    """Sample a field at the cell centres of a frame, returned as a GridField."""
    values = np.stack([field(frame.centres_slab(k)) for k in range(frame.counts[2])], axis=2)
    origin = np.asarray(frame.origin) + frame.pitch / 2
    return GridField(values.transpose(1, 0, 2), origin, frame.pitch, units=frame.units)
