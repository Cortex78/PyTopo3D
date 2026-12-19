"""Run a topology optimisation described by a case file of signed distance fields.

This is the solver side of an exchange driven by another program, such as an
nTop Run Command block::

    python -m pytopo3d.sdf.case case.json

The case file names CSV point maps of signed distance, composes them into a
design space, supports, loads and reserved regions, and lists the sampled
fields to write back. No surface mesh is built, read or written. See the
"Case files" section of docs/sdf.md for the schema.

Outputs are cached. The key is a SHA-256 over the canonical case JSON, the
bytes of every input field file, the package version and a digest of the
sdf, core and utils sources. When output/manifest.json carries that key and
every file it lists exists, the run returns at once. The manifest is written last, through
a temporary file and os.replace, so a reader that waits for it never sees
partial outputs. A stale manifest is removed before a new solve starts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from pytopo3d.sdf import io
from pytopo3d.sdf.checks import design_report
from pytopo3d.sdf.discretize import Load, discretize
from pytopo3d.sdf.fields import GridField, difference, intersection, offset, union
from pytopo3d.sdf.frame import Frame
from pytopo3d.sdf.solve import solve

MANIFEST = "manifest.json"
LOG = "case.log"
FORMAT = "pytopo3d.case/1"
MANIFEST_FORMAT = "pytopo3d.case.manifest/1"

# Output kinds and their default file names.
DEFAULT_FILES = {
    "density_csv": "density.csv",
    "body_csv": "body.csv",
    "distance_vdb": "distance.vdb",
    "body_vdb": "body.vdb",
    "npz": "body.npz",
}
VDB_KINDS = ("distance_vdb", "body_vdb")

# Length of one case unit in metres, for converting a modulus given in pascals.
LENGTH_IN_METRES = {"mm": 1e-3, "m": 1.0}
PRESSURE_IN_PASCALS = {"Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "GPa": 1e9, "N/mm2": 1e6, "N/m2": 1.0}

KNOWN_KEYS = {
    "format", "units", "frame", "fields", "design", "supports", "loads", "keep_out", "keep_in",
    "volfrac", "filter_radius", "penal", "maxloop", "tolx", "samples", "E", "nu", "output",
    "description",
}

logger = logging.getLogger("pytopo3d.sdf.case")


class CaseError(Exception):
    """A failure attributed to one stage of the run."""

    def __init__(self, stage, reason):
        super().__init__(f"{stage}: {reason}")
        self.stage = stage
        self.reason = reason


class _Stage:
    """Name the stage that is running and time it."""

    def __init__(self, timings):
        self.timings = timings
        self.name = "startup"

    def __call__(self, name):
        self.name = name
        return self

    def __enter__(self):
        self.start = time.perf_counter()
        logger.info("stage %s", self.name)
        return self

    def __exit__(self, kind, value, tb):
        self.timings[self.name] = round(time.perf_counter() - self.start, 6)
        return False


# Version and cache key ---------------------------------------------------


def package_version() -> str:
    """Installed version, else the version in a source checkout's pyproject.toml."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        return version("pytopo3d")
    except PackageNotFoundError:
        pass
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    try:
        import tomllib

        with open(pyproject, "rb") as handle:
            return str(tomllib.load(handle)["project"]["version"])
    except Exception:  # noqa: BLE001 - any failure leaves the version unknown
        return "unknown"


# Package folders whose code shapes a result: the field layer, the optimiser
# and the utilities it calls (assembly, filter, solver, stiffness, OC update).
SOURCE_FOLDERS = ("sdf", "core", "utils")


def source_files():
    """The source files covered by the cache key, as (relative name, path) pairs."""
    root = Path(__file__).resolve().parents[1]
    return [(f"{folder}/{path.name}", path)
            for folder in SOURCE_FOLDERS for path in sorted((root / folder).glob("*.py"))]


def source_digest() -> str:
    """SHA-256 of the solver and field sources, so a code change invalidates the cache."""
    digest = hashlib.sha256()
    for name, path in source_files():
        digest.update(f"{name}\0".encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def canonical(data) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode()


def case_hash(case: dict, field_paths: dict) -> str:
    """SHA-256 over the canonical case, every field file and the code identity."""
    digest = hashlib.sha256()
    digest.update(b"case\0" + canonical(case) + b"\0")
    for name in sorted(field_paths):
        data = Path(field_paths[name]).read_bytes()
        digest.update(f"field\0{name}\0{len(data)}\0".encode())
        digest.update(data)
    digest.update(f"version\0{package_version()}\0".encode())
    digest.update(f"source\0{source_digest()}\0".encode())
    return digest.hexdigest()


# Parsing -----------------------------------------------------------------


def _number(value, name, *, positive=False, integer=False, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if integer and int(value) != value:
        raise ValueError(f"{name} must be an integer")
    value = int(value) if integer else float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if low is not None and value < low or high is not None and value > high:
        raise ValueError(f"{name} must lie in [{low}, {high}]")
    return value


def _flag(value, name):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _vector(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} needs three numbers")
    return tuple(_number(v, f"{name}[{i}]") for i, v in enumerate(value))


def read_case(path):
    """Parse a case file and return (case dict, its directory)."""
    path = Path(path)
    with open(path, encoding="utf-8") as handle:
        case = json.load(handle)
    if not isinstance(case, dict):
        raise ValueError("the case file must hold one JSON object")
    unknown = set(case) - KNOWN_KEYS
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)}")
    if case.get("format", FORMAT) != FORMAT:
        raise ValueError(f"format must be {FORMAT!r}")
    return case, path.resolve().parent


def resolve(base: Path, value) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def field_specs(case, base):
    """Map each field name to (path, scale, outside)."""
    fields = case.get("fields")
    if not isinstance(fields, dict) or not fields:
        raise ValueError("fields must map at least one name to a point map file")
    specs = {}
    for name, entry in fields.items():
        if not isinstance(name, str) or not name:
            raise ValueError("field names must be nonempty strings")
        if isinstance(entry, str):
            entry = {"path": entry}
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError(f"field {name!r} needs a path")
        extra = set(entry) - {"path", "scale", "outside"}
        if extra:
            raise ValueError(f"field {name!r} has unknown keys {sorted(extra)}")
        scale = _number(entry.get("scale", 1.0), f"fields.{name}.scale", positive=True)
        outside = entry.get("outside", "inf")
        outside = math.inf if outside == "inf" else _number(outside, f"fields.{name}.outside")
        path = resolve(base, entry["path"])
        if not path.is_file():
            raise ValueError(f"field {name!r}: no file {entry['path']}")
        specs[name] = (path, scale, outside)
    return specs


def load_fields(specs, units):
    fields = {}
    for name, (path, scale, outside) in specs.items():
        grid = io.read_point_map(path, units=units, outside=outside)
        if scale != 1.0:
            grid = GridField(grid.values * scale, grid.origin, grid.spacing, outside=outside,
                             units=units)
        logger.info("field %s: %s samples, spacing %.6g %s, origin %s, values in [%.6g, %.6g]",
                    name, "x".join(map(str, grid.values.shape)), grid.spacing, units,
                    np.round(grid.origin, 6).tolist(), grid.values.min(), grid.values.max())
        fields[name] = grid
    return fields


# A signed distance has |grad| = 1 at its surface. A map whose values are in
# another length unit than its coordinates shows a slope near 0.001 or 1000.
SLOPE_RANGE = (0.2, 5.0)


def surface_slope(grid):
    """Median |grad| of a sampled field at samples next to a sign change, or None."""
    values = grid.values
    sign = values > 0
    near = np.zeros(values.shape, dtype=bool)
    for axis in range(3):
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        lower[axis] = slice(None, -1)
        upper[axis] = slice(1, None)
        change = sign[tuple(lower)] != sign[tuple(upper)]
        near[tuple(lower)] |= change
        near[tuple(upper)] |= change
    if not near.any():
        return None
    slope = np.linalg.norm(np.stack(np.gradient(values, grid.spacing), axis=-1), axis=-1)
    return float(np.median(slope[near]))


def check_distance_units(fields):
    """Refuse a field whose surface slope shows values and coordinates in different units.

    Offsets, the filter radius and the frame are lengths in the case units, so
    a map whose distances are a thousand times too small would make an offset
    of 1 mm grow a support or load region by 1 m and select the whole body
    without any other error.
    """
    low, high = SLOPE_RANGE
    for name, grid in fields.items():
        slope = surface_slope(grid)
        if slope is None:
            logger.warning("field %s has no sign change on its lattice; slope not checked", name)
            continue
        logger.info("field %s: median |grad| %.4g at its surface", name, slope)
        if not low <= slope <= high:
            raise ValueError(
                f"field {name!r} changes by {slope:.4g} case units per unit length at its "
                f"surface, where a signed distance changes by 1; its values and coordinates "
                f"are probably in different units (set fields.{name}.scale)")


def build(expr, fields, where="expression"):
    """Compose fields from an expression of names, union, intersection, difference and offset."""
    if isinstance(expr, str):
        if expr not in fields:
            raise ValueError(f"{where} names an unknown field {expr!r}")
        return fields[expr]
    if not isinstance(expr, dict) or len(expr) != 1:
        raise ValueError(f"{where} must be a field name or an object with one operator")
    (op, args), = expr.items()
    if op == "field":
        return build(args, fields, where)
    if op in ("union", "intersection", "difference"):
        if not isinstance(args, list) or len(args) < (2 if op == "difference" else 1):
            raise ValueError(f"{where}: {op} needs a list of expressions")
        parts = [build(a, fields, f"{where}.{op}[{i}]") for i, a in enumerate(args)]
        return {"union": union, "intersection": intersection, "difference": difference}[op](*parts)
    if op == "offset":
        if not isinstance(args, list) or len(args) != 2:
            raise ValueError(f"{where}: offset needs [expression, distance]")
        return offset(build(args[0], fields, f"{where}.offset"), _number(args[1], f"{where}.offset distance"))
    raise ValueError(f"{where}: unknown operator {op!r}")


def build_frame(case, units):
    spec = case.get("frame")
    if not isinstance(spec, dict):
        raise ValueError("frame must be an object")
    pitch = _number(spec.get("pitch"), "frame.pitch", positive=True)
    if "counts" in spec:
        extra = set(spec) - {"origin", "pitch", "counts"}
        if extra:
            raise ValueError(f"frame has unknown keys {sorted(extra)}")
        counts = spec["counts"]
        if not isinstance(counts, list) or len(counts) != 3:
            raise ValueError("frame.counts needs three integers")
        counts = tuple(_number(n, "frame.counts", integer=True, positive=True) for n in counts)
        return Frame(_vector(spec.get("origin"), "frame.origin"), pitch, counts, units)
    if "bounds" in spec:
        extra = set(spec) - {"bounds", "pitch", "padding"}
        if extra:
            raise ValueError(f"frame has unknown keys {sorted(extra)}")
        bounds = spec["bounds"]
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError("frame.bounds needs [lower, upper]")
        padding = _number(spec.get("padding", 0), "frame.padding", integer=True, low=0)
        return Frame.from_bounds(_vector(bounds[0], "frame.bounds[0]"),
                                 _vector(bounds[1], "frame.bounds[1]"), pitch,
                                 padding=padding, units=units)
    raise ValueError("frame needs either origin, pitch and counts, or bounds and pitch")


def modulus(case, units):
    """The modulus in force per square case length, or None."""
    value = case.get("E")
    if value is None:
        return None
    if isinstance(value, dict):
        extra = set(value) - {"value", "units"}
        if extra:
            raise ValueError(f"E has unknown keys {sorted(extra)}")
        unit = value.get("units")
        if unit not in PRESSURE_IN_PASCALS:
            raise ValueError(f"E.units must be one of {sorted(PRESSURE_IN_PASCALS)}")
        pascals = _number(value.get("value"), "E.value", positive=True) * PRESSURE_IN_PASCALS[unit]
        return pascals * LENGTH_IN_METRES[units] ** 2
    E = _number(value, "E", positive=True)
    if units == "mm" and E > 1e7:
        logger.warning("E = %.4g looks like pascals; with units mm a plain E is read as N/mm2. "
                       "Give {\"value\": %.4g, \"units\": \"Pa\"} to mean pascals.", E, E)
    return E


def output_spec(case, base):
    spec = case.get("output", {})
    if not isinstance(spec, dict):
        raise ValueError("output must be an object")
    extra = set(spec) - {"directory", "files", "half_width", "smoothing_compensation",
                         "require_vdb", "padding", "surface", "surface_spacing"}
    if extra:
        raise ValueError(f"output has unknown keys {sorted(extra)}")
    directory = resolve(base, spec.get("directory", "output"))
    files = spec.get("files", list(DEFAULT_FILES))
    if isinstance(files, list):
        files = {kind: DEFAULT_FILES.get(kind) for kind in files}
    if not isinstance(files, dict) or not files:
        raise ValueError("output.files must be a list of kinds or a map kind -> file name")
    unknown = set(files) - set(DEFAULT_FILES)
    if unknown:
        raise ValueError(f"output.files has unknown kinds {sorted(unknown)}; use {sorted(DEFAULT_FILES)}")
    names = {}
    for kind, name in files.items():
        if not isinstance(name, str) or not name or Path(name).name != name or name in (MANIFEST, LOG):
            raise ValueError(f"output.files.{kind} must be a plain file name")
        names[kind] = name
    if len(set(names.values())) != len(names):
        raise ValueError("output files must have distinct names")
    if "npz" in names and not names["npz"].endswith(".npz"):
        raise ValueError("output.files.npz must end in .npz")
    return dict(
        directory=directory,
        files=names,
        half_width=_number(spec.get("half_width", 3.0), "output.half_width", positive=True),
        smoothing_compensation=_number(spec.get("smoothing_compensation", io.NTOP_VDB_SMOOTHING),
                                       "output.smoothing_compensation", low=0.0),
        require_vdb=_flag(spec.get("require_vdb", False), "output.require_vdb"),
        padding=_number(spec.get("padding", 2), "output.padding", integer=True, low=1),
        surface=_surface(spec.get("surface", "smooth")),
        surface_spacing=(None if spec.get("surface_spacing") is None else
                         _number(spec["surface_spacing"], "output.surface_spacing", positive=True)),
    )


def _surface(value):
    if value not in ("smooth", "lattice"):
        raise ValueError('output.surface must be "smooth" or "lattice"')
    return value


def output_directory(case_path) -> Path:
    """The output directory of a case, or None when the case cannot be read that far."""
    try:
        case, base = read_case(case_path)
        return output_spec(case, base)["directory"]
    except Exception:  # noqa: BLE001
        return None


# Cache -------------------------------------------------------------------


def cached(directory: Path, key: str):
    """The manifest if it records this key and every output it lists exists."""
    path = directory / MANIFEST
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or manifest.get("hash") != key or manifest.get("status") != "ok":
        return None
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        return None
    for entry in outputs.values():
        name = entry.get("file") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not (directory / name).is_file():
            return None
    return manifest


def _atomic(path: Path, write):
    """Write through a temporary file in the same directory, then rename over path."""
    temporary = path.with_name(f".partial-{path.name}")
    if temporary.exists():
        temporary.unlink()
    write(temporary)
    os.replace(temporary, path)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Outputs -----------------------------------------------------------------


def body_grid(result, padding, surface="lattice", spacing=None):
    """Result.body() sampled on the lattice of the distance field.

    With surface "smooth" the distance comes from the quintic B-spline of the
    density on a finer lattice, and the body is Result.smooth_body().

    Samples where the input design field is undefined (outside its point map)
    are +inf there; they are clipped to the diagonal of the sampled box, which
    bounds every true distance inside it, so writers receive finite values.
    """
    if surface == "smooth":
        distance = result.smooth_distance_field(padding=padding, spacing=spacing)
        body = result.smooth_body(distance)
    else:
        distance = result.distance_field(padding=padding)
        body = result.body(padding=padding)
    values = np.asarray(body(distance.positions()), dtype=float)
    bound = distance.spacing * float(np.linalg.norm(np.asarray(distance.values.shape) - 1))
    values = np.clip(np.nan_to_num(values, nan=bound, posinf=bound, neginf=-bound), -bound, bound)
    return distance, GridField(values, distance.origin, distance.spacing, units=distance.units)


def write_outputs(result, spec, frame, key, extra_metadata):
    directory = spec["directory"]
    files = spec["files"]
    written, skipped = {}, {}
    density = result.density_field()
    distance = body = None
    if any(kind in files for kind in ("body_csv", "distance_vdb", "body_vdb", "npz")):
        distance, body = body_grid(result, spec["padding"], spec["surface"], spec["surface_spacing"])

    def record(kind, field, write):
        path = directory / files[kind]
        _atomic(path, write)
        written[kind] = dict(
            file=files[kind], path=str(path.resolve()), bytes=path.stat().st_size,
            sha256=_digest(path), samples=list(field.values.shape),
            origin=[float(v) for v in field.origin], spacing=float(field.spacing),
        )
        logger.info("wrote %s (%s)", files[kind], kind)

    if "density_csv" in files:
        record("density_csv", density, lambda p: io.write_point_map(p, density))
    if "body_csv" in files:
        record("body_csv", body, lambda p: io.write_point_map(p, body))
    if "npz" in files:
        meta = dict(frame=frame.to_dict(), hash=key, kind="body", **extra_metadata)
        record("npz", body, lambda p: io.save_npz(p, body, **meta))
    for kind, field in (("distance_vdb", distance), ("body_vdb", body)):
        if kind not in files:
            continue
        try:
            io._openvdb()
        except ImportError as exc:
            if spec["require_vdb"]:
                raise
            skipped[kind] = f"OpenVDB unavailable: {exc}".splitlines()[0]
            logger.warning("skipped %s: %s", files[kind], skipped[kind])
            continue
        record(kind, field, lambda p, f=field, n=kind.split("_")[0]: io.write_vdb(
            p, f, name=n, half_width=spec["half_width"],
            smoothing_compensation=spec["smoothing_compensation"]))
    return written, skipped


# Run ---------------------------------------------------------------------


def run(case_path) -> dict:
    """Run a case and return its manifest. Raises CaseError naming the failed stage."""
    timings = {}
    stage = _Stage(timings)
    started = time.perf_counter()
    try:
        with stage("read case"):
            case, base = read_case(case_path)
            units = case.get("units", "mm")
            if units not in LENGTH_IN_METRES:
                raise ValueError(f"units must be one of {sorted(LENGTH_IN_METRES)}")
            spec = output_spec(case, base)
            specs = field_specs(case, base)
            spec["directory"].mkdir(parents=True, exist_ok=True)
        with stage("cache check"):
            key = case_hash(case, {name: s[0] for name, s in specs.items()})
            hit = cached(spec["directory"], key)
            if hit is not None:
                logger.info("cache hit %s", key)
                return dict(hit, cache_hit=True)
            stale = spec["directory"] / MANIFEST
            if stale.exists():
                stale.unlink()
                logger.info("removed a stale manifest")
        with stage("read fields"):
            fields = load_fields(specs, units)
            check_distance_units(fields)
        with stage("build problem"):
            frame = build_frame(case, units)
            design = build(case.get("design"), fields, "design")
            for name in ("supports", "loads", "keep_out", "keep_in"):
                if not isinstance(case.get(name, []), list):
                    raise ValueError(f"{name} must be a list")
            supports = [build(e, fields, f"supports[{i}]") for i, e in enumerate(case.get("supports", []))]
            loads = []
            for i, entry in enumerate(case.get("loads", [])):
                if not isinstance(entry, dict) or set(entry) - {"region", "force", "name"}:
                    raise ValueError(f"loads[{i}] needs region and force only (and an optional name)")
                loads.append(Load(build(entry.get("region"), fields, f"loads[{i}].region"),
                                  _vector(entry.get("force"), f"loads[{i}].force")))
            keep_out = [build(e, fields, f"keep_out[{i}]") for i, e in enumerate(case.get("keep_out", []))]
            keep_in = [build(e, fields, f"keep_in[{i}]") for i, e in enumerate(case.get("keep_in", []))]
            volfrac = _number(case.get("volfrac"), "volfrac", low=1e-6, high=1.0)
            radius = _number(case.get("filter_radius"), "filter_radius", positive=True)
            penal = _number(case.get("penal", 3.0), "penal", positive=True)
            maxloop = _number(case.get("maxloop", 200), "maxloop", integer=True, low=0)
            tolx = _number(case.get("tolx", 0.01), "tolx", low=0.0)
            samples = _number(case.get("samples", 4), "samples", integer=True, low=1)
            E = modulus(case, units)
            nu = case.get("nu")
            if nu is not None and abs(_number(nu, "nu") - 0.3) > 1e-12:
                logger.warning("nu = %s requested; the solver element uses 0.3", nu)
        with stage("discretize"):
            problem = discretize(frame, design, supports=supports, loads=loads,
                                 keep_out=keep_out, keep_in=keep_in, samples=samples)
            logger.info("frame %s cells at %.6g %s, design volume %.6g %s^3, %d support cells",
                        "x".join(map(str, frame.counts)), frame.pitch, units,
                        problem.design_volume, units, int(problem.support_mask.sum()))
        with stage("solve"):
            result = solve(problem, volfrac, radius, penal=penal, maxloop=maxloop, tolx=tolx)
            info = result.info
            report = design_report(result.density, problem, info)
            logger.info("%s after %d updates, compliance %.6g (solver)", info["stop_reason"],
                        info["iterations"], info["compliance"])
        with stage("write outputs"):
            meta = dict(stop_reason=str(info["stop_reason"]), iterations=int(info["iterations"]))
            written, skipped = write_outputs(result, spec, frame, key, meta)
        with stage("manifest"):
            manifest = dict(
                format=MANIFEST_FORMAT,
                status="ok",
                hash=key,
                package_version=package_version(),
                case_file=Path(case_path).name,
                units=units,
                frame=dict(frame.to_dict(), lower=frame.lower.tolist(), upper=frame.upper.tolist()),
                counts=list(frame.counts),
                pitch=frame.pitch,
                cells=int(np.prod(frame.counts)),
                active_cells=int((problem.occupancy > 0).sum()),
                support_cells=int(problem.support_mask.sum()),
                applied_force=problem.force_field.reshape(-1, 3).sum(0).tolist(),
                volfrac=volfrac,
                filter_radius=radius,
                penal=penal,
                maxloop=maxloop,
                tolx=tolx,
                samples=samples,
                stop_reason=str(info["stop_reason"]),
                iterations=int(info["iterations"]),
                change=float(info["change"]),
                compliance_solver=float(info["compliance"]),
                compliance=None if E is None else result.compliance(E),
                compliance_units=None if E is None else f"N {units}",
                modulus=E,
                modulus_units=f"N/{units}^2",
                poisson_ratio_used=0.3,
                volume_fraction=report["volume_fraction"],
                solver_volume_fraction=report["solver_volume_fraction"],
                material_volume=report["material_volume"],
                design_volume=report["design_volume"],
                outputs=written,
                skipped=skipped,
                log=LOG,
            )
            timings["total"] = round(time.perf_counter() - started, 6)
            manifest["timings"] = timings
            _atomic(spec["directory"] / MANIFEST, lambda p: p.write_text(
                json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"))
            logger.info("manifest written, %s", key)
        return dict(manifest, cache_hit=False)
    except CaseError:
        raise
    except Exception as exc:  # noqa: BLE001 - every failure is reported with its stage
        logger.error("failed during %s\n%s", stage.name, traceback.format_exc())
        reason = " ".join(f"{type(exc).__name__}: {exc}".split())
        raise CaseError(stage.name, reason) from exc


def main(argv=None) -> int:
    """Console entry. stdout carries one status line, stderr one error line on failure.

    Library log records and Python warnings go to the log file in the output
    directory, not to the console, so a calling program can parse both streams.
    """
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] in ("-h", "--help"):
        print("usage: python -m pytopo3d.sdf.case <case.json>", file=sys.stderr)
        return 2
    case_path = Path(argv[0])
    package = logging.getLogger("pytopo3d")
    warnings_logger = logging.getLogger("py.warnings")
    saved = dict(level=package.level, handlers=list(package.handlers),
                 propagate=package.propagate, warn_propagate=warnings_logger.propagate)
    # Console handlers that other modules attach would mix records into stdout.
    for existing in saved["handlers"]:
        package.removeHandler(existing)
    package.propagate = False
    warnings_logger.propagate = False
    logging.captureWarnings(True)
    handler = None
    directory = output_directory(case_path)
    if directory is not None:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(directory / LOG, mode="a", encoding="utf-8")
        except OSError:
            handler = None
    if handler is None:
        handler = logging.NullHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    package.addHandler(handler)
    warnings_logger.addHandler(handler)
    package.setLevel(logging.INFO)
    try:
        logger.info("run %s", case_path.name)
        manifest = run(case_path)
    except CaseError as exc:
        print(f"PYTOPO3D ERROR during {exc.stage}: {exc.reason}", file=sys.stderr)
        return 1
    finally:
        package.removeHandler(handler)
        warnings_logger.removeHandler(handler)
        handler.close()
        logging.captureWarnings(False)
        for existing in saved["handlers"]:
            package.addHandler(existing)
        package.setLevel(saved["level"])
        package.propagate = saved["propagate"]
        warnings_logger.propagate = saved["warn_propagate"]
    if manifest["cache_hit"]:
        state = "cache hit"
    else:
        state = f"{manifest['stop_reason']} after {manifest['iterations']} updates"
    print(f"PYTOPO3D OK {manifest['hash'][:12]} {state}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
