# Signed distance fields in and out (development)

`pytopo3d.sdf` defines a problem with signed distance fields and returns
sampled fields with their world frame. No module in the package builds,
reads or writes a surface mesh. `tests/test_sdf.py` fails if one imports
trimesh, scikit-image or another mesh library. The legacy STL functions
remain available elsewhere in the package and are not used here.

Start with the [runnable bracket](../examples/12_sdf_bracket.py).

## Frame

A `Frame(origin, pitch, counts, units)` places the solver lattice in
world coordinates. Cell `(i, j, k)` in public `(x, y, z)` order occupies
`origin + pitch * [i, i+1] x [j, j+1] x [k, k+1]`. Arrays keep the solver
layout `[y, x, z]`. `Frame.from_bounds(lower, upper, pitch, padding=0)`
covers a box with whole cells, centred on it. An 8 x 4 x 6 box at pitch 1
gives 192 cells. The mesh voxelizer in `import_design_space` gives
9 x 5 x 7 = 315 cells for the same box.

## Fields

A field is any callable from points `(..., 3)` to values `(...)`, negative
inside. `sphere`, `box`, `cylinder` and `half_space` are exact distances.
`union`, `intersection`, `difference`, `complement`, `offset` and
`translate` compose fields. Min and max keep a true distance only outside
and inside respectively. `GridField` interpolates samples trilinearly and
returns `outside` (+inf by default) beyond its lattice. `sample(field, frame)`
samples at cell centres. Use `checks.eikonal(field, points, step, band=...)`
before relying on distance values rather than signs.

## Discretization

```python
import pytopo3d.sdf as sdf

frame = sdf.Frame.from_bounds((0, 0, 0), (60, 15, 30), 2.5)
problem = sdf.discretize(
    frame, sdf.box((0, 0, 0), (60, 15, 30)),
    supports=[sdf.box((-5, -5, -5), (1, 20, 35))],
    loads=[sdf.Load(sdf.box((55, -5, -5), (65, 20, 3)), (0, 0, -100.0))],
    keep_out=[sdf.cylinder((32, 7.5, 17), (0, 1, 0), 6.0, 40.0)],
)
result = sdf.solve(problem, volfrac=0.3, filter_radius=3.75)
```

| Input | Field rule |
|---|---|
| design, keep_out | Occupancy alpha is the fraction of `samples^3` midpoints with `design <= 0` and every `keep_out > 0`. Sign counting needs no distance property. |
| supports | Every available cell a support touches is fixed at its eight corners. |
| Load(region, force) | The total force is spread over the material inside the region, in proportion to its volume. The sum equals the force to rounding. |
| LoadDensity(t) | A force per unit volume, integrated over the material midpoints of each cell. |
| keep_in | Every available cell the body touches is reserved at density one. |

Cells with alpha below `floor` (1e-3) are excluded. At least one support and
one load are required; there are no index-space defaults. The filter radius
is a world length. `Result.compliance(E)` converts the solver value to force
times length: a cube of side h has stiffness proportional to E h, so
`C = C_solver / (E h)`.

## Finite cell formulation

`top3d(..., occupancy=alpha)` weights the physics by alpha:

    E_e     = Emin + (E0 - Emin) alpha_e rho_e^p
    V       = sum_e alpha_e rho_e  <=  volfrac * sum_e alpha_e
    rho~_i  = sum_j H_ij alpha_j x_j / sum_j H_ij alpha_j

The filter is implemented by scaling the columns of H, so the same matrix
carries the weights through the adjoint. A uniform density stays uniform
through the weighted filter. Derivatives of compliance and volume match
central differences to 1e-5 with and without projection. With alpha = 1
everywhere the densities equal the legacy solver to 1e-10 and the
compliance to 1e-10 relative; sums are accumulated in a different order.
With obstacles the weighted filter excludes void cells from the
denominator, unlike the legacy obstacle filter, so the golden-master
contract applies only without `occupancy`.

## Outputs

| Method | Field |
|---|---|
| `Result.density_field()` | Physical density at cell centres, trilinear, zero outside. |
| `Result.distance_field()` | Signed distance to the 0.5 iso-surface by fast marching (scikit-fmm, second order), padded with void so the body closes. |
| `Result.body()` | `max(distance, available)`: the optimized body cut back to the input design space. Where material reaches the design boundary the input field itself bounds the body. |
| `Result.smooth_distance_field(spacing=None)` | Signed distance to the 0.5 level set of a quintic B-spline (C4) of the density, on a lattice of the given spacing (default a third of the pitch). Cells the solver held, excluded or kept solid, are first filled harmonically from the design cells, so their voxel outline does not reach the surface. |
| `Result.smooth_body()` | The smooth distance cut to the design space and joined to the exact kept-in bodies, which enter through their own fields rather than their cells. |

The trilinear `distance_field()` is only C0 across cell faces, and held cells
print their outline into it as steps. The smooth surface removes both. On a
ball sampled at 2 mm cells its level set was within 0.1 mm of the sphere on a
0.5 mm lattice. The harmonic fill continues the design density through a held
block, but it cannot recover the exact profile inside it, so a block across a
surface still moves that surface, by less than half as much as without the fill.

On a sphere of radius 6 cells built from its occupancy, the redistanced field
was within 0.35 cell of the exact distance, 0.09 cell RMS, within two cells of
the surface. Mean |grad| there was 1.016. Install scikit-fmm with
`pip install pytopo3d[sdf]`.

## Exchange

| Format | Functions | Notes |
|---|---|---|
| `.npz` | `io.save_npz`, `io.load_npz` | Values `[ix, iy, iz]`, origin, spacing, units and outside value. Exact round trip. |
| CSV point map | `io.write_point_map`, `io.read_point_map` | Rows `x, y, z, s` without a header. Reading requires a complete regular lattice; scattered samples are refused because interpolating them needs a triangulation. |
| OpenVDB | `io.write_vdb`, `io.read_vdb` | Float grid, linear transform: index `(i, j, k)` at `origin + spacing * (i, j, k)`. Level sets keep `|phi| < half_width * spacing` active and sign-fill the interior. Needs `conda install -c conda-forge openvdb`. |

With OpenVDB 14 from conda-forge, a level set written and read back kept
the sign at every test point and matched to float32 wherever all eight
trilinear neighbours lie inside the stored band. OpenVDB's own
`createLevelSetSphere`, read through `io.read_vdb`, matched the exact sphere
within 0.0021 for a 0.1 voxel. OpenVDB 11 names the module `pyopenvdb`;
`io` accepts either name. On Windows, use conda-forge's OpenBLAS
(`libblas=*=*openblas`): with the default MKL build, NumPy matrix products
in the same process crashed.

## Reading the fields in nTop

Measured with nTop 6.6.2 on a sphere of radius 10 mm sampled at 1 mm, at 40
test points through `evaluate_field`.

| Route | Chain | Result |
|---|---|---|
| OpenVDB level set | `import_voxel_grid[1.1.0]` (mm), `implicit_from_voxel_grid[1.1.0]` | Samples are placed at `origin + spacing * (i, j, k)`, with no half-voxel shift. A 3-voxel band is enough: nTop returns distances far from the band identical to those from a 30-voxel band. nTop smooths the samples: the level set moves inward by `0.18 h^2 K`, where `K = k1 + k2` is the sum of principal curvatures (residual 0.0034 mm over spheres, cylinders, a plane and voids at h = 0.5 and 1 mm). It is zero on a plane, and a void shrinks as a convex body does. `io.write_vdb(..., smoothing_compensation=io.NTOP_VDB_SMOOTHING)` writes `phi - 0.1845 * laplace(phi)` (discrete Laplacian in voxel units, linear extension at the lattice boundary), which cancels the mean bias: through nTop, 0.144 mm became -0.003 mm on a sphere of radius 2.5 h, and the plane stayed exact. The scatter that remains depends on the lattice and falls with R/h: 0.035 mm at R = 2.5 h, 0.008 mm at R = 10 h. Write with OpenVDB 11: nTop warns on the version 225 files that OpenVDB 14 writes, though it reads them. |
| CSV point map | `import_real_point_map` (mm), `field_from_point_map[1.1.0]` with interpolation 4 | Samples are placed at their coordinates and interpolated trilinearly: within 0.010 mm of `GridField`. Values are returned without units, multiplied by the block's Scale input. Interpolation 0 to 2 return the nearest sample, and 3 returns zero. |

## Case files

`python -m pytopo3d.sdf.case case.json` runs one problem described by a
JSON file, for a calling program such as an nTop Run Command block. Paths
are relative to the case file. Every field is a CSV point map read with
`io.read_point_map`; its values are distances in the case units, multiplied
by `scale` when given (use 1000 for a map whose coordinates are in
millimetres but whose values are in metres). `scale` multiplies the values
only, never the coordinates. Each field must change by about one case unit
per unit length at its surface, as a signed distance does: a median slope
outside 0.2 to 5 next to its sign changes stops the run during `read fields`,
because offsets and radii in the wrong unit would otherwise select the wrong
cells without any other error.

```json
{
  "units": "mm",
  "frame": {"bounds": [[-86, -23, -12], [86, 23, 137]], "pitch": 2.0, "padding": 1},
  "fields": {
    "body": "fields/body.csv",
    "drills": {"path": "fields/drills.csv", "scale": 1000},
    "bore": "fields/bore.csv",
    "ear_neg": "fields/ear_neg.csv",
    "ear_pos": "fields/ear_pos.csv"
  },
  "design": "body",
  "supports": [{"offset": ["drills", 1.0]}],
  "loads": [
    {"region": {"intersection": [{"offset": ["bore", 1.0]}, "ear_neg"]}, "force": [0, 0, 6000]},
    {"region": {"intersection": [{"offset": ["bore", 1.0]}, "ear_pos"]}, "force": [0, 0, 6000]}
  ],
  "keep_out": [],
  "keep_in": [],
  "volfrac": 0.3,
  "filter_radius": 4.0,
  "penal": 3,
  "maxloop": 200,
  "tolx": 0.01,
  "E": 71000,
  "output": {"directory": "out", "files": ["density_csv", "body_csv", "body_vdb", "npz"]}
}
```

| Key | Meaning |
|---|---|
| `units` | `mm` (default) or `m`. Lengths, the pitch, offsets and the filter radius are in these units; forces are in newtons. |
| `frame` | Either `origin`, `pitch`, `counts`, or `bounds` (`[lower, upper]`), `pitch` and optional `padding` in cells, as `Frame.from_bounds`. |
| `fields` | Name to file, or to `{"path", "scale", "outside"}`. `outside` is the value beyond the sampled lattice, `+inf` by default (exterior). |
| `design`, `supports[]`, `keep_out[]`, `keep_in[]`, `loads[].region` | Expressions: a field name, `{"field": name}`, `{"union": [...]}`, `{"intersection": [...]}`, `{"difference": [base, removed, ...]}` or `{"offset": [expr, d]}`, which grows the body by d. |
| `loads[]` | `{"region": expr, "force": [Fx, Fy, Fz]}`, the total force on the material inside the region. |
| `volfrac`, `filter_radius` | Required. The radius is a length. |
| `penal`, `maxloop`, `tolx`, `samples` | Defaults 3, 200, 0.01 and 4 (occupancy subsamples per axis). |
| `E` | Optional, for the physical compliance in N times length. A number is in N per square case unit (N/mm2, that is MPa, for `mm`); `{"value": 71e9, "units": "Pa"}` is converted. `nu` is recorded only: the element uses 0.3. |
| `output` | `directory` (default `output`), `files`, `half_width` (3 voxels), `smoothing_compensation` (default `io.NTOP_VDB_SMOOTHING`), `padding` (2 cells of void around the result), `surface` (`smooth`, the default, or `lattice` for `Result.body()`), `surface_spacing` (default a third of the pitch) and `require_vdb` (`true` or `false`, default `false`). |

`files` is a list of kinds or a map from kind to file name. The kinds are
`density_csv` (density at cell centres), `body_csv` and `body_vdb`
(`Result.body()`, the result cut back to the design space), `distance_vdb`
(`Result.distance_field()`, without the cut) and `npz` (the body with its
frame). Body samples where the design field is undefined are clipped to the
diagonal of the sampled box, so every writer receives finite values. Without
the OpenVDB module the VDB kinds are skipped and listed under `skipped` in
the manifest, unless `require_vdb` is true.

The run is cached by a SHA-256 over the canonical case JSON, the bytes of
every field file, the package version and a digest of the `sdf`, `core`
and `utils` sources. If `manifest.json` in the output directory carries that hash and
every output it lists exists, the command returns at once and touches no
file. Otherwise a stale manifest is deleted first, each output is written to
a temporary name and renamed into place, and the manifest is written last
in the same way. A reader that waits for a manifest with the expected hash
therefore never sees partial outputs. The manifest records the hash, stage
timings, solver and physical compliance, the achieved volume fraction,
iterations, stop reason, counts, pitch, applied force and, for every
output, its file name, absolute path, size, SHA-256 and lattice.

On success the command prints one line, `PYTOPO3D OK <hash prefix> <state>`,
and exits 0. On failure it prints `PYTOPO3D ERROR during <stage>: <reason>`
on stderr and exits 1; 2 means a wrong command line. Log records, Python
warnings and tracebacks go to `case.log` in the output directory, when the
case can be read far enough to name one.

## Not verified

- The VDB bias at edges, corners and walls thinner than about four voxels,
  and the volume of the imported body.
- The point-map field used where nTop expects an implicit body, and the
  units nTop then gives its values.
- Accuracy of occupancy for very thin walls below one subcell.
- The case driver against nTop itself: the Run Command block, the point
  map export of each region and the units nTop writes.
- Performance on large grids. The SciPy solver dominates, as in the legacy path.
- Every solver limit in [limitations](limitations.md) still applies:
  one load case, compliance under a volume bound, eight-corner supports.
