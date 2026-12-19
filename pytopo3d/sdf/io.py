"""Exchange sampled fields as NumPy archives, CSV point maps and OpenVDB grids.

Every format here stores samples of a field on a regular lattice together
with its world placement. None stores or reconstructs a surface mesh.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pytopo3d.sdf.fields import GridField

FORMAT = "pytopo3d.sdf.grid/1"


def save_npz(path, field: GridField, **metadata) -> Path:
    """Write values [ix, iy, iz], origin, spacing and units to one .npz file."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("use a .npz path")
    header = dict(
        format=FORMAT, layout="xyz", units=field.units, outside=field.outside,
        placement="sample (i, j, k) at origin + spacing * (i, j, k)", **metadata,
    )
    np.savez(
        path, values=field.values, origin=field.origin, spacing=np.float64(field.spacing),
        header=np.asarray(json.dumps(header)),
    )
    return path


def load_npz(path) -> GridField:
    with np.load(path, allow_pickle=False) as data:
        header = json.loads(str(data["header"]))
        if header.get("format") != FORMAT or header.get("layout") != "xyz":
            raise ValueError(f"{path} is not a {FORMAT} archive")
        return GridField(
            data["values"], data["origin"], float(data["spacing"]),
            outside=float(header["outside"]), units=header["units"],
        )


def write_point_map(path, field: GridField) -> Path:
    """Write x, y, z, s rows without a header, the layout of a scalar point map."""
    path = Path(path)
    points = field.positions().reshape(-1, 3)
    rows = np.column_stack([points, field.values.reshape(-1)])
    np.savetxt(path, rows, delimiter=",", fmt="%.10g")
    return path


def read_point_map(path, *, units="mm", outside=np.inf, rtol=1e-6) -> GridField:
    """Read x, y, z, s rows that sample a complete regular lattice.

    Scattered samples are refused: interpolating them needs a triangulation
    or radial basis functions, neither of which belongs to this exchange.
    """
    rows = np.loadtxt(path, delimiter=",", ndmin=2)
    if rows.ndim != 2 or rows.shape[1] != 4 or not np.isfinite(rows).all():
        raise ValueError("expected finite rows x, y, z, s without a header")
    axes = [np.unique(rows[:, i]) for i in range(3)]
    if any(len(a) < 2 for a in axes):
        raise ValueError("a lattice needs at least two samples on every axis")
    steps = np.concatenate([np.diff(a) for a in axes])
    spacing = float(np.median(steps))
    if np.abs(steps - spacing).max() > rtol * max(spacing, 1.0) * 10:
        # Unique coordinates of a regular lattice can only differ by rounding.
        raise ValueError("samples are not on one regular lattice of equal spacing")
    shape = tuple(len(a) for a in axes)
    if rows.shape[0] != np.prod(shape):
        raise ValueError("the samples do not fill a complete lattice")
    origin = np.array([a[0] for a in axes])
    index = np.rint((rows[:, :3] - origin) / spacing).astype(int)
    error = np.abs(origin + index * spacing - rows[:, :3]).max()
    if error > rtol * max(spacing, np.abs(rows[:, :3]).max(), 1.0):
        raise ValueError("samples deviate from the lattice")
    values = np.full(shape, np.nan)
    values[index[:, 0], index[:, 1], index[:, 2]] = rows[:, 3]
    if np.isnan(values).any():
        raise ValueError("duplicate samples leave lattice points empty")
    return GridField(values, origin, spacing, outside=outside, units=units)


def _openvdb():
    try:
        import openvdb
    except ImportError:
        try:  # OpenVDB 11 and earlier name the module pyopenvdb
            import pyopenvdb as openvdb
        except ImportError as exc:
            raise ImportError(
                "OpenVDB exchange uses the openvdb Python module, distributed by "
                "conda-forge: `conda install -c conda-forge openvdb`."
            ) from exc
    return openvdb


# Measured with nTop 6.6.2: implicit_from_voxel_grid moves a level set inward
# by about NTOP_VDB_SMOOTHING * h^2 * (k1 + k2), k1 + k2 the sum of principal
# curvatures (spheres, cylinders, a plane and voids, h = 0.5 and 1 mm).
NTOP_VDB_SMOOTHING = 0.1845


def compensate_smoothing(values, coefficient):
    """Return ``values - coefficient * laplace(values)``.

    The Laplacian is the discrete 7-point one in voxel units, so for a signed
    distance sampled at spacing h it approximates h^2 (k1 + k2) at the surface.
    A reader that smooths by ``coefficient * h^2 * (k1 + k2)`` then returns the
    original zero level set on average. On planes the correction is zero.
    Edges, corners and walls thinner than a few voxels are not covered.
    """
    from scipy import ndimage

    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("smoothing compensation needs finite samples")
    if coefficient == 0:
        return values.copy()
    # Odd reflection extends the field linearly past the lattice, so the
    # boundary layer sees no false curvature.
    padded = np.pad(values, 1, mode="reflect", reflect_type="odd")
    return values - coefficient * ndimage.laplace(padded)[1:-1, 1:-1, 1:-1]


def write_vdb(path, field: GridField, *, name="sdf", grid_class="level_set", half_width=3.0,
              smoothing_compensation=0.0) -> Path:
    """Write a float grid whose voxel (i, j, k) holds sample (i, j, k).

    The linear transform places index (i, j, k) at origin + spacing * (i, j, k),
    so OpenVDB voxel centres coincide with the samples. A level set keeps the
    narrow band |phi| < half_width * spacing active, stores the background
    half_width * spacing and sign-fills the interior. A fog volume stores every
    value with background 0.

    ``smoothing_compensation`` pre-corrects a level set for a reader that
    smooths it; see ``compensate_smoothing``. Pass ``NTOP_VDB_SMOOTHING`` for
    nTop's ``implicit_from_voxel_grid``.
    """
    vdb = _openvdb()
    values = field.values
    if smoothing_compensation:
        if grid_class != "level_set":
            raise ValueError("smoothing compensation applies to level sets only")
        values = compensate_smoothing(values, smoothing_compensation)
    values = np.ascontiguousarray(values, dtype=np.float32)
    if grid_class == "level_set":
        background = float(half_width * field.spacing)
        if not half_width > 0:
            raise ValueError("half_width must be positive")
        band = np.where(np.abs(values) < background, values, np.float32(background))
        grid = vdb.FloatGrid(background)
        grid.copyFromArray(np.ascontiguousarray(band), ijk=(0, 0, 0), tolerance=0)
        grid.signedFloodFill()
        grid.gridClass = vdb.GridClass.LEVEL_SET
    elif grid_class == "fog":
        grid = vdb.FloatGrid(0.0)
        grid.copyFromArray(values, ijk=(0, 0, 0), tolerance=0)
        grid.gridClass = vdb.GridClass.FOG_VOLUME
    else:
        raise ValueError("grid_class must be 'level_set' or 'fog'")
    transform = vdb.createLinearTransform(voxelSize=field.spacing)
    # OpenVDB 11 exposes the post-translation as translate()
    translate = getattr(transform, "postTranslate", None) or transform.translate
    translate(tuple(float(v) for v in field.origin))
    grid.transform = transform
    grid.name = name
    vdb.write(str(path), grids=[grid])
    return Path(path)


def read_vdb(path, name=None, *, units="mm") -> GridField:
    """Read a float grid with a uniform, axis-aligned linear transform.

    The dense box covers the active voxels plus one voxel of margin; values
    outside it take the background (or its negated interior value for level sets).
    """
    vdb = _openvdb()
    grid = vdb.read(str(path), name) if name else vdb.readAll(str(path))[0][0]
    t = grid.transform
    if not t.isLinear:
        raise ValueError("only linear transforms are supported")
    voxel = np.asarray(t.voxelSize(), dtype=float)
    if not np.allclose(voxel, voxel[0], rtol=1e-9):
        raise ValueError("voxels must be cubes")
    origin = np.asarray(t.indexToWorld((0, 0, 0)), dtype=float)
    for axis in range(3):
        step = np.zeros(3, dtype=int)
        step[axis] = 1
        delta = np.asarray(t.indexToWorld(tuple(int(v) for v in step))) - origin
        expected = np.zeros(3)
        expected[axis] = voxel[0]
        if not np.allclose(delta, expected, rtol=1e-9, atol=1e-12 * voxel[0]):
            raise ValueError("the transform must be axis aligned, without rotation")
    lo, hi = grid.evalActiveVoxelBoundingBox()
    lo = np.asarray(lo) - 1
    hi = np.asarray(hi) + 1
    dense = np.zeros(tuple(int(v) for v in hi - lo + 1), dtype=np.float32)
    grid.copyToArray(dense, ijk=tuple(int(v) for v in lo))
    outside = float(grid.background)
    world = origin + voxel[0] * lo
    return GridField(dense.astype(float), world, float(voxel[0]), outside=outside, units=units)
