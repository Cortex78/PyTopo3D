"""Signed distance fields in and out: frame, occupancy, finite cell physics and exchange."""

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import pytopo3d.sdf as sdf
from pytopo3d.core.optimizer import _boundary, _evaluator, top3d
from pytopo3d.core.physical import DensityMap
from pytopo3d.sdf import checks, io

PACKAGE = Path(sdf.__file__).parent
FORBIDDEN = ("trimesh", "skimage", "stl", "pymeshlab", "open3d", "meshio")


def test_package_never_imports_a_mesh_library():
    for path in PACKAGE.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                assert name.split(".")[0] not in FORBIDDEN, f"{path.name} imports {name}"
    code = (
        "import sys, pytopo3d.sdf, pytopo3d.sdf.io, pytopo3d.sdf.checks, pytopo3d.sdf.redistance;"
        f"bad=[m for m in sys.modules if m.split('.')[0] in {FORBIDDEN!r}];"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


def test_frame_matches_an_aligned_box_cell_for_cell():
    frame = sdf.Frame.from_bounds((0, 0, 0), (8, 4, 6), 1.0)
    assert frame.counts == (8, 4, 6) and frame.shape == (4, 8, 6)
    alpha = sdf.occupancy(sdf.box((0, 0, 0), (8, 4, 6)), frame)
    # The mesh voxelizer gives 9 x 5 x 7 = 315 cells for this box.
    assert alpha.sum() == 192 and np.all(alpha == 1)


def test_frame_is_centred_and_padded():
    frame = sdf.Frame.from_bounds((1, 2, 3), (2.2, 2.5, 3.5), 0.5, padding=1)
    assert frame.counts == (5, 3, 3)
    np.testing.assert_allclose((frame.lower + frame.upper) / 2, (1.6, 2.25, 3.25))
    assert sdf.Frame.from_dict(frame.to_dict()) == frame


def test_occupancy_uses_solver_layout_y_first():
    frame = sdf.Frame((0, 0, 0), 1.0, (10, 4, 6))
    alpha = sdf.occupancy(sdf.box((5, 1, 0), (7, 2, 3)), frame)
    ys, xs, zs = np.nonzero(alpha)
    assert set(ys) == {1} and set(xs) == {5, 6} and set(zs) == {0, 1, 2}
    centres = frame.centres()
    assert np.allclose(centres[1, 5, 0], (5.5, 1.5, 0.5))


def test_occupancy_of_a_sphere_converges_to_its_volume():
    frame = sdf.Frame.from_bounds((-5, -5, -5), (5, 5, 5), 1.0)
    exact = 4 / 3 * np.pi * 4.3**3
    errors = []
    for q in (2, 4, 8):
        volume = sdf.occupancy(sdf.sphere((0.2, -0.1, 0.3), 4.3), frame, q).sum()
        errors.append(abs(volume - exact) / exact)
    assert errors[-1] < 2e-3 and errors[-1] < errors[0]


def test_primitives_are_exact_distances():
    rng = np.random.default_rng(1)
    p = rng.uniform(-3, 3, (2000, 3))
    for field in (
        sdf.box((-1, -0.5, -2), (1, 0.5, 2)),
        sdf.cylinder((0.1, 0.2, 0), (0, 1, 1), 0.8, 2.0),
        sdf.sphere((0, 0, 0), 1.2),
    ):
        report = checks.eikonal(field, p, 1e-5)
        # Creases of the medial axis are a measure-zero set; random points miss them.
        assert abs(report["mean"] - 1) < 1e-3
    np.testing.assert_allclose(sdf.box((0, 0, 0), (2, 2, 2))(np.array([[3.0, 3.0, 1.0]])), np.sqrt(2))


def _cantilever(frame, hole=True):
    design = sdf.box(frame.lower, frame.upper)
    keep_out = [sdf.cylinder((6.3, 1.5, 1.5), (0, 1, 0), 0.9, 10)] if hole else []
    return sdf.discretize(
        frame,
        design,
        supports=[sdf.box((-1, -1, -1), (0.5, 9, 9))],
        loads=[sdf.Load(sdf.box((11.5, -1, -1), (13, 9, 0.6)), (0, 0, -2.0))],
        keep_out=keep_out,
    )


def test_loads_are_conserved_and_supports_hold_material():
    frame = sdf.Frame((0, 0, 0), 1.0, (12, 3, 3))
    d = _cantilever(frame)
    np.testing.assert_allclose(d.force_field.reshape(-1, 3).sum(0), (0, 0, -2.0), atol=1e-14)
    assert not (d.support_mask & d.obstacle_mask).any()
    assert d.support_mask[:, 0, :].all() and not d.support_mask[:, 1:, :].any()
    assert (d.occupancy[d.obstacle_mask] == 0).all()
    assert 0 < d.design_volume < 12 * 3 * 3


def test_force_density_integrates_to_weight():
    frame = sdf.Frame((0, 0, 0), 0.5, (8, 4, 4))
    d = sdf.discretize(
        frame,
        sdf.box((0, 0, 0), (4, 2, 2)),
        supports=[sdf.box((-1, -1, -1), (0.2, 3, 3))],
        loads=[sdf.LoadDensity(lambda p: np.broadcast_to([0.0, 0.0, -7.85e-6], p.shape))],
    )
    np.testing.assert_allclose(d.force_field.reshape(-1, 3).sum(0), (0, 0, -7.85e-6 * 16), rtol=1e-12)


@pytest.mark.parametrize("beta", [0.0, 4.0])
def test_finite_cell_derivatives_match_finite_differences(beta):
    rng = np.random.default_rng(7)
    nx, ny, nz = 6, 3, 3
    shape = (ny, nx, nz)
    weights = rng.uniform(0.3, 1.0, shape)
    mask, _, ndof, F, free, _ = _boundary(nx, ny, nz, None, None, None, None)
    ev, _ = _evaluator(shape, 1.6, mask, None, ndof, F, free, False, weights)
    density = DensityMap(ev.H, ev.Hs, ev.obstacle_mask, None, np, ev.weights)
    x = rng.uniform(0.2, 0.9, shape)

    def objective(trial):
        rho, derivative = density(trial, beta)
        return ev.evaluate(rho, 3.0, derivative)[0]

    rho, derivative = density(x, beta)
    _, dc, dv = ev.evaluate(rho, 3.0, derivative)
    step = 1e-6
    for index in [(0, 0, 0), (1, 3, 2), (2, 5, 1), (1, 2, 0)]:
        e = np.zeros(shape)
        e[index] = step
        fd_c = (objective(x + e) - objective(x - e)) / (2 * step)
        fd_v = (density.volume(x + e, beta) - density.volume(x - e, beta)) / (2 * step)
        assert fd_c == pytest.approx(dc[index], rel=1e-5)
        assert fd_v == pytest.approx(dv[index], rel=1e-6, abs=1e-12)


def test_weighted_filter_keeps_a_uniform_density_uniform():
    rng = np.random.default_rng(3)
    shape = (3, 5, 4)
    weights = rng.uniform(0.01, 1.0, shape)
    mask, _, ndof, F, free, _ = _boundary(5, 3, 4, None, None, None, None)
    ev, _ = _evaluator(shape, 2.2, mask, None, ndof, F, free, False, weights)
    rho, _ = DensityMap(ev.H, ev.Hs, ev.obstacle_mask, None, np, ev.weights)(np.full(shape, 0.37), 0.0)
    np.testing.assert_allclose(rho, 0.37, rtol=1e-13)


def test_full_occupancy_reproduces_the_legacy_solver():
    kwargs = dict(nelx=8, nely=3, nelz=3, volfrac=0.3, penal=3.0, rmin=1.5, disp_thres=0.5,
                  maxloop=6, return_info=True)
    legacy, a = top3d(**kwargs)
    weighted, b = top3d(**kwargs, occupancy=np.ones((3, 8, 3)))
    np.testing.assert_allclose(weighted, legacy, rtol=0, atol=1e-10)
    # Row sums are accumulated in a different order: equal to rounding, not bitwise.
    assert b["compliance"] == pytest.approx(a["compliance"], rel=1e-10)
    assert b["occupancy"]["partial_cells"] == 0


def test_solve_respects_the_weighted_budget_and_keep_out():
    frame = sdf.Frame((0, 0, 0), 1.0, (12, 3, 3))
    d = _cantilever(frame)
    result = sdf.solve(d, 0.35, 1.5, maxloop=5)
    rho, alpha = result.density, d.occupancy
    assert (rho[d.obstacle_mask] == 0).all()
    assert (alpha * rho).sum() <= 0.35 * alpha.sum() * (1 + 1e-9)
    report = checks.design_report(rho, d, result.info)
    assert report["volume_fraction"] == pytest.approx(result.info["volume_fraction"], rel=1e-12)
    assert result.info["frame"] == frame.to_dict()
    assert result.compliance(2.0) == pytest.approx(result.info["compliance"] / 2.0)
    centre = np.array([[6.3, 1.5, 1.5]])
    np.testing.assert_allclose(result.density_field()(centre), 0.0, atol=0.5)


def test_redistanced_sphere_is_accurate_and_converges():
    pytest.importorskip("skfmm")
    rng = np.random.default_rng(0)
    errors = []
    for pitch in (1.0, 0.5):
        frame = sdf.Frame.from_bounds((-10, -10, -10), (10, 10, 10), pitch)
        sphere = sdf.sphere((0.3, -0.2, 0.1), 6.0)
        phi = sdf.redistance.distance_from_density(sdf.occupancy(sphere, frame, 8), frame)
        p = rng.uniform(-9, 9, (20000, 3))
        p = p[np.abs(sphere(p)) < 2 * pitch]
        report = checks.compare(phi, sphere, p)
        errors.append(report["rms"] / pitch)
        assert report["max"] < 0.5 * pitch
        assert checks.eikonal(phi, p, 0.05 * pitch)["mean"] == pytest.approx(1, abs=0.05)
    assert errors[1] < errors[0] * 1.2


def test_optimized_body_keeps_the_design_surface_exactly():
    pytest.importorskip("skfmm")
    frame = sdf.Frame((0, 0, 0), 1.0, (12, 3, 3))
    d = _cantilever(frame)
    result = sdf.solve(d, 0.6, 1.5, maxloop=3)
    body = result.body()
    hole = np.array([[6.3, 1.5, 1.5]])
    # Inside the hole the body is bounded by the original keep-out field, not a resample.
    assert body(hole)[0] >= d.available(hole)[0] - 1e-12 > 0
    assert checks.topology(body, frame)["components"] >= 1


def test_npz_and_point_map_round_trip(tmp_path):
    field = sdf.sample(sdf.sphere((1, 2, 3), 1.5), sdf.Frame((0, 1, 2), 0.25, (8, 9, 10)))
    again = io.load_npz(io.save_npz(tmp_path / "f.npz", field))
    np.testing.assert_array_equal(again.values, field.values)
    np.testing.assert_array_equal(again.origin, field.origin)
    mapped = io.read_point_map(io.write_point_map(tmp_path / "f.csv", field))
    np.testing.assert_allclose(mapped.values, field.values, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(mapped.origin, field.origin, atol=1e-12)
    assert mapped.spacing == pytest.approx(field.spacing, rel=1e-12)


def test_scattered_point_maps_are_refused(tmp_path):
    rows = np.random.default_rng(2).uniform(0, 1, (60, 4))
    path = tmp_path / "scattered.csv"
    np.savetxt(path, rows, delimiter=",")
    with pytest.raises(ValueError):
        io.read_point_map(path)


def test_vdb_level_set_round_trip_and_openvdb_convention(tmp_path):
    try:
        vdb = io._openvdb()
    except ImportError:
        pytest.skip("OpenVDB Python module not installed")
    frame = sdf.Frame((-3, -2, -1), 0.2, (30, 25, 20))
    sphere = sdf.sphere((0.1, 0.3, 0.9), 1.7)
    field = sdf.sample(sphere, frame)
    back = io.read_vdb(io.write_vdb(tmp_path / "s.vdb", field), "sdf")
    p = np.random.default_rng(4).uniform(frame.lower + 0.2, frame.upper - 0.2, (5000, 3))
    assert np.array_equal(np.sign(back(p)), np.sign(field(p)))
    # Values are exact (to float32) where every trilinear neighbour lies inside
    # the stored band |phi| < 3 * spacing; beyond it they are clamped.
    band = np.abs(sphere(p)) < 3 * 0.2 - np.sqrt(3) * 0.2
    np.testing.assert_allclose(back(p[band]), field(p[band]), atol=1e-5)
    # OpenVDB's own level set sphere, read through the same convention.
    grid = vdb.createLevelSetSphere(radius=1.3, center=(0.4, -0.2, 0.6), voxelSize=0.1, halfWidth=3)
    vdb.write(str(tmp_path / "ref.vdb"), grids=[grid])
    reference = io.read_vdb(tmp_path / "ref.vdb")
    q = np.random.default_rng(5).normal(size=(4000, 3))
    q = (0.4, -0.2, 0.6) + 1.3 * q / np.linalg.norm(q, axis=1, keepdims=True) * np.random.default_rng(6).uniform(0.9, 1.1, (4000, 1))
    exact = sdf.sphere((0.4, -0.2, 0.6), 1.3)
    assert checks.compare(reference, exact, q)["max"] < 0.1 * 0.1


def test_smoothing_compensation_follows_the_curvature_sum():
    c = io.NTOP_VDB_SMOOTHING
    h, radius = 0.5, 4.0
    frame = sdf.Frame.from_bounds((-6, -6, -6), (6, 6, 6), h)
    sphere = sdf.sample(sdf.sphere((0.13, -0.07, 0.21), radius), frame)
    shift = io.compensate_smoothing(sphere.values, c) - sphere.values
    surface = np.abs(sphere.values) < h
    # On a sphere the 7-point Laplacian is h^2 * 2 / r, r the distance to the centre.
    np.testing.assert_allclose(shift[surface].mean(), -c * h**2 * 2 / radius, rtol=0.05)
    plane = sdf.sample(sdf.half_space((0, 0, 0.3), (0, 0, 1)), frame)
    np.testing.assert_allclose(io.compensate_smoothing(plane.values, c), plane.values, atol=1e-12)
    with pytest.raises(ValueError):
        io.compensate_smoothing(np.array([[[0.0, np.inf]]]), c)


def test_bracket_example_writes_fields(tmp_path, monkeypatch):
    pytest.importorskip("skfmm")
    import runpy

    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "12_sdf_bracket.py"))
    distance = io.load_npz(tmp_path / "bracket_sdf.npz")
    mapped = io.read_point_map(tmp_path / "bracket_sdf.csv")
    np.testing.assert_allclose(mapped.values, distance.values, rtol=1e-9, atol=1e-9)
    density = io.read_point_map(tmp_path / "bracket_density.csv")
    assert density.values.shape == (24, 6, 12)
    assert (distance.values < 0).any() and (distance.values > 0).any()
