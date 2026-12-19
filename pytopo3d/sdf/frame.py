"""World frame of the analysis lattice: origin, cell size, counts and units."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class Frame:
    """Place the unit-cube lattice of the solver in world coordinates.

    Cell (i, j, k), counted in public (x, y, z) order, occupies
    origin + pitch * ([i, i+1] x [j, j+1] x [k, k+1]). Its centre is
    origin + pitch * (i + 1/2, j + 1/2, k + 1/2). Arrays on the frame keep the
    solver layout [y, x, z]. Node (i, j, k) sits at origin + pitch * (i, j, k).
    """

    origin: tuple
    pitch: float
    counts: tuple
    units: str = "mm"

    def __post_init__(self):
        origin = tuple(float(v) for v in np.asarray(self.origin, dtype=float).ravel())
        if len(origin) != 3 or not all(math.isfinite(v) for v in origin):
            raise ValueError("origin needs three finite coordinates")
        if isinstance(self.pitch, bool) or not isinstance(self.pitch, Real):
            raise ValueError("pitch must be a real number")
        pitch = float(self.pitch)
        if not math.isfinite(pitch) or pitch <= 0:
            raise ValueError("pitch must be finite and positive")
        counts = tuple(self.counts)
        if len(counts) != 3 or not all(
            isinstance(n, Integral) and not isinstance(n, bool) and n >= 1 for n in counts
        ):
            raise ValueError("counts needs three positive integers (nelx, nely, nelz)")
        if not isinstance(self.units, str) or not self.units:
            raise ValueError("units must be a nonempty name such as 'mm'")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "pitch", pitch)
        object.__setattr__(self, "counts", tuple(int(n) for n in counts))

    @classmethod
    def from_bounds(cls, lower, upper, pitch, *, padding=0, units="mm"):
        """Cover a world box with whole cells, centred on the box.

        A box whose extents are whole multiples of the pitch is matched face to
        face. padding adds that many empty cells on every side.
        """
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        if lower.shape != (3,) or upper.shape != (3,) or not np.all(upper > lower):
            raise ValueError("bounds need three coordinates each, with upper > lower")
        if isinstance(padding, bool) or not isinstance(padding, Integral) or padding < 0:
            raise ValueError("padding must be a nonnegative integer")
        pitch = float(pitch)
        if not math.isfinite(pitch) or pitch <= 0:
            raise ValueError("pitch must be finite and positive")
        ratio = (upper - lower) / pitch
        cells = np.maximum(1, np.ceil(ratio - 1e-9 * np.maximum(1.0, ratio))).astype(int)
        centre = (lower + upper) / 2
        origin = centre - pitch * (cells / 2 + padding)
        return cls(tuple(origin), pitch, tuple(int(n + 2 * padding) for n in cells), units)

    @property
    def shape(self):
        """Solver array shape (nely, nelx, nelz)."""
        nx, ny, nz = self.counts
        return (ny, nx, nz)

    @property
    def cell_volume(self):
        return self.pitch**3

    @property
    def lower(self):
        return np.asarray(self.origin)

    @property
    def upper(self):
        return self.lower + self.pitch * np.asarray(self.counts)

    def centres_slab(self, k):
        """World centres of layer z = k as an array [y, x, 3] of (x, y, z)."""
        nx, ny, _ = self.counts
        o, h = self.origin, self.pitch
        x = o[0] + h * (np.arange(nx) + 0.5)
        y = o[1] + h * (np.arange(ny) + 0.5)
        out = np.empty((ny, nx, 3))
        out[..., 0] = x[None, :]
        out[..., 1] = y[:, None]
        out[..., 2] = o[2] + h * (k + 0.5)
        return out

    def centres(self):
        """World centres of every cell as an array [y, x, z, 3] of (x, y, z)."""
        return np.stack([self.centres_slab(k) for k in range(self.counts[2])], axis=2)

    def nodes(self):
        """World nodes as an array [y, x, z, 3] of (x, y, z), one more per axis."""
        nx, ny, nz = self.counts
        o, h = self.origin, self.pitch
        y, x, z = np.meshgrid(np.arange(ny + 1), np.arange(nx + 1), np.arange(nz + 1), indexing="ij")
        return np.stack([o[0] + h * x, o[1] + h * y, o[2] + h * z], axis=-1)

    def offsets(self, samples):
        """Midpoint offsets of a samples^3 rule inside one cell, shape (samples^3, 3)."""
        if isinstance(samples, bool) or not isinstance(samples, Integral) or samples < 1:
            raise ValueError("samples must be a positive integer")
        line = ((np.arange(samples) + 0.5) / samples - 0.5) * self.pitch
        grid = np.stack(np.meshgrid(line, line, line, indexing="ij"), axis=-1)
        return grid.reshape(-1, 3)

    def to_dict(self):
        return dict(origin=list(self.origin), pitch=self.pitch, counts=list(self.counts), units=self.units)

    @classmethod
    def from_dict(cls, data):
        return cls(tuple(data["origin"]), float(data["pitch"]), tuple(data["counts"]), data["units"])
