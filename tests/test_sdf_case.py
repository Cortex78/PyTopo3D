"""Case files: a driver that reads point maps, solves and writes cached field outputs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import pytopo3d.sdf as sdf
from pytopo3d.sdf import case as driver
from pytopo3d.sdf import io

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("trimesh", "skimage", "stl", "pymeshlab", "open3d", "meshio")


def _write_fields(folder, design_upper=(12.0, 3.0, 3.0)):
    """Sample a cantilever box, a clamp at x = 0 and a tip pad as point maps."""
    lattice = sdf.GridField(np.zeros((37, 20, 20)), (-3.0, -3.5, -3.5), 0.5)
    points = lattice.positions()
    regions = {
        "design": sdf.box((0, 0, 0), design_upper),
        "clamp": sdf.box((-2, -1, -1), (0.6, 4, 4)),
        "tip": sdf.box((11.0, -1, 2.0), (13, 4, 4)),
        "hole": sdf.cylinder((6.0, 1.5, 1.5), (0, 1, 0), 0.7, 6.0),
    }
    for name, field in regions.items():
        grid = sdf.GridField(field(points), lattice.origin, lattice.spacing)
        io.write_point_map(folder / f"{name}.csv", grid)


def _case(folder, **changes):
    case = {
        "units": "mm",
        "frame": {"origin": [0, 0, 0], "pitch": 1.0, "counts": [12, 3, 3]},
        "fields": {"design": "design.csv", "clamp": "clamp.csv", "tip": "tip.csv",
                   "hole": {"path": "hole.csv", "scale": 1.0}},
        "design": {"difference": ["design", "hole"]},
        "supports": ["clamp"],
        "loads": [{"region": {"intersection": ["tip", "design"]}, "force": [0, 0, -10.0]}],
        "volfrac": 0.4,
        "filter_radius": 1.5,
        "maxloop": 8,
        "E": 71000.0,
        "output": {"directory": "out"},
    }
    case.update(changes)
    path = folder / "case.json"
    path.write_text(json.dumps(case, indent=2))
    return path


def _cli(case_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, "-m", "pytopo3d.sdf.case", str(case_path)],
                          capture_output=True, text=True, cwd=case_path.parent, env=env)


def test_case_runs_writes_a_manifest_and_hits_the_cache(tmp_path):
    pytest.importorskip("skfmm")
    _write_fields(tmp_path)
    path = _case(tmp_path)
    first = _cli(path)
    assert first.returncode == 0, first.stderr
    assert first.stdout.splitlines() == [first.stdout.strip()] and first.stdout.startswith("PYTOPO3D OK")
    assert first.stderr == ""
    out = tmp_path / "out"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "ok" and len(manifest["hash"]) == 64
    assert manifest["counts"] == [12, 3, 3] and manifest["pitch"] == 1.0
    assert manifest["iterations"] <= 8 and manifest["stop_reason"] in ("converged", "maxloop")
    np.testing.assert_allclose(manifest["applied_force"], [0, 0, -10.0], atol=1e-12)
    assert manifest["compliance"] == pytest.approx(manifest["compliance_solver"] / 71000.0)
    assert manifest["volume_fraction"] <= 0.4 * (1 + 1e-9)
    assert {"read case", "cache check", "solve", "write outputs", "total"} <= set(manifest["timings"])
    assert (out / "case.log").is_file()
    for kind in ("density_csv", "body_csv", "npz"):
        assert (out / manifest["outputs"][kind]["file"]).is_file()
    for kind in driver.VDB_KINDS:
        assert (kind in manifest["outputs"]) != (kind in manifest["skipped"])
    density = io.read_point_map(out / "density.csv")
    assert density.values.shape == (12, 3, 3)
    body = io.load_npz(out / "body.npz")
    assert np.isfinite(body.values).all()
    assert (body.values < 0).any() and (body.values > 0).any()
    assert not list(out.glob(".partial-*"))

    stamps = {p.name: p.stat().st_mtime_ns for p in out.iterdir() if p.name != "case.log"}
    second = _cli(path)
    assert second.returncode == 0, second.stderr
    assert "cache hit" in second.stdout and manifest["hash"][:12] in second.stdout
    assert {p.name: p.stat().st_mtime_ns for p in out.iterdir() if p.name != "case.log"} == stamps
    assert json.loads((out / "manifest.json").read_text())["hash"] == manifest["hash"]
    assert "cache hit" in (out / "case.log").read_text()


def test_changed_inputs_change_the_hash(tmp_path):
    _write_fields(tmp_path)
    path = _case(tmp_path)
    case, base = driver.read_case(path)
    paths = {name: spec[0] for name, spec in driver.field_specs(case, base).items()}
    key = driver.case_hash(case, paths)
    assert driver.case_hash(case, paths) == key
    _write_fields(tmp_path, design_upper=(12.0, 3.0, 2.5))
    assert driver.case_hash(case, paths) != key
    _write_fields(tmp_path)
    assert driver.case_hash(case, paths) == key
    assert driver.case_hash(dict(case, volfrac=0.3), paths) != key
    # Key order and whitespace of the case file do not matter.
    path.write_text(json.dumps(dict(reversed(list(case.items())))))
    assert driver.case_hash(driver.read_case(path)[0], paths) == key


def test_missing_openvdb_skips_the_vdb_outputs(tmp_path, monkeypatch):
    pytest.importorskip("skfmm")

    def absent():
        raise ImportError("no openvdb module")

    monkeypatch.setattr(io, "_openvdb", absent)
    _write_fields(tmp_path)
    manifest = driver.run(_case(tmp_path, maxloop=3))
    assert manifest["status"] == "ok" and not manifest["cache_hit"]
    assert set(manifest["skipped"]) == set(driver.VDB_KINDS)
    assert not any((tmp_path / "out" / name).exists() for name in ("distance.vdb", "body.vdb"))
    assert driver.run(tmp_path / "case.json")["cache_hit"]

    path = _case(tmp_path, maxloop=3, output={"directory": "strict", "require_vdb": True})
    with pytest.raises(driver.CaseError) as error:
        driver.run(path)
    assert error.value.stage == "write outputs"
    assert not (tmp_path / "strict" / "manifest.json").exists()


def test_vdb_outputs_read_back_when_openvdb_is_present(tmp_path):
    pytest.importorskip("skfmm")
    try:
        io._openvdb()
    except ImportError:
        pytest.skip("OpenVDB Python module not installed")
    _write_fields(tmp_path)
    files = {"body_vdb": "body.vdb", "npz": "body.npz"}
    manifest = driver.run(_case(tmp_path, maxloop=3,
                                output={"directory": "out", "files": files,
                                        "smoothing_compensation": 0.0}))
    assert set(manifest["outputs"]) == set(files) and not manifest["skipped"]
    stored = io.load_npz(tmp_path / "out" / "body.npz")
    read = io.read_vdb(tmp_path / "out" / "body.vdb")
    band = np.abs(stored.values) < 2 * stored.spacing
    points = stored.positions()[band]
    np.testing.assert_allclose(read(points), stored(points), atol=1e-5)


def test_failures_name_their_stage_on_one_line(tmp_path):
    _write_fields(tmp_path)
    path = _case(tmp_path, design={"union": ["design", "missing"]})
    run = _cli(path)
    assert run.returncode == 1
    lines = run.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("PYTOPO3D ERROR during build problem:")
    assert "missing" in lines[0]
    assert "Traceback" in (tmp_path / "out" / "case.log").read_text()
    assert not (tmp_path / "out" / "manifest.json").exists()

    (tmp_path / "broken.json").write_text("{not json")
    run = _cli(tmp_path / "broken.json")
    assert run.returncode == 1 and run.stderr.startswith("PYTOPO3D ERROR during read case:")


def test_expressions_and_scale(tmp_path):
    _write_fields(tmp_path)
    fields = driver.load_fields({"a": (tmp_path / "design.csv", 1.0, np.inf),
                                 "m": (tmp_path / "design.csv", 1e-3, np.inf)}, "mm")
    np.testing.assert_allclose(fields["m"].values, fields["a"].values * 1e-3)
    p = np.array([[6.0, 1.5, 1.5], [6.0, 1.5, 3.6]])
    grown = driver.build({"offset": ["a", 0.5]}, fields)
    np.testing.assert_allclose(grown(p), fields["a"](p) - 0.5)
    both = driver.build({"intersection": [{"field": "a"}, {"union": ["a", "m"]}]}, fields)
    assert np.isfinite(both(p)).all()
    for bad in ({"difference": ["a"]}, {"offset": ["a"]}, {"smooth": ["a"]}, 3, "b"):
        with pytest.raises(ValueError):
            driver.build(bad, fields)


def test_case_module_imports_no_mesh_library():
    code = (
        "import sys, pytopo3d.sdf.case;"
        f"bad=[m for m in sys.modules if m.split('.')[0] in {FORBIDDEN!r}];"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stdout + run.stderr


def test_the_cache_key_covers_the_solver_utilities():
    names = {name for name, _ in driver.source_files()}
    for name in ("sdf/case.py", "core/optimizer.py", "utils/solver.py", "utils/filter.py",
                 "utils/assembly.py", "utils/oc_update.py", "utils/stiffness.py"):
        assert name in names


def test_distances_in_the_wrong_unit_stop_the_run(tmp_path):
    _write_fields(tmp_path)
    fields = driver.load_fields({"mm": (tmp_path / "design.csv", 1.0, np.inf)}, "mm")
    assert driver.surface_slope(fields["mm"]) == pytest.approx(1.0, abs=0.05)
    driver.check_distance_units(fields)
    # Values in metres on millimetre coordinates: an offset of 1 would grow the region by 1 m.
    path = _case(tmp_path, fields={"design": "design.csv", "clamp": {"path": "clamp.csv", "scale": 1e-3},
                                   "tip": "tip.csv", "hole": "hole.csv"})
    with pytest.raises(driver.CaseError) as error:
        driver.run(path)
    assert error.value.stage == "read fields" and "'clamp'" in error.value.reason
    path = _case(tmp_path, fields={"design": "design.csv", "clamp": "clamp.csv",
                                   "tip": {"path": "tip.csv", "scale": 1000}, "hole": "hole.csv"})
    with pytest.raises(driver.CaseError) as error:
        driver.run(path)
    assert error.value.stage == "read fields" and "'tip'" in error.value.reason


def test_require_vdb_must_be_a_boolean(tmp_path):
    _write_fields(tmp_path)
    path = _case(tmp_path, output={"directory": "out", "require_vdb": "false"})
    with pytest.raises(driver.CaseError) as error:
        driver.run(path)
    assert error.value.stage == "read case" and "require_vdb" in error.value.reason


def test_a_malformed_manifest_is_a_cache_miss(tmp_path):
    key = "0" * 64
    for manifest in ([1, 2], {"hash": key, "status": "ok", "outputs": {"npz": "body.npz"}},
                     {"hash": key, "status": "ok", "outputs": {"npz": {}}},
                     {"hash": key, "status": "ok"}):
        (tmp_path / driver.MANIFEST).write_text(json.dumps(manifest))
        assert driver.cached(tmp_path, key) is None
