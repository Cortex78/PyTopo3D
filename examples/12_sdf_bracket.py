"""Signed distance fields in, signed distance fields out, without a surface mesh.

A 60 x 15 x 30 mm plate with a 6 mm bore is fixed at x = 0 and loaded by
100 N downwards on a pad at the far bottom edge. Every region is a field.
Outputs are sampled fields with their world frame:

  bracket_density.csv   x, y, z, density at cell centres (scalar point map)
  bracket_sdf.csv       x, y, z, signed distance of the optimized body (mm)
  bracket_sdf.npz       the same distance field with origin, spacing and units
  bracket_sdf.vdb       an OpenVDB level set, when the openvdb module is present

Run from any directory: python examples/12_sdf_bracket.py
"""

from pathlib import Path

import numpy as np

import pytopo3d.sdf as sdf
from pytopo3d.sdf import checks, io

PITCH = 2.5  # mm per cell
frame = sdf.Frame.from_bounds((0, 0, 0), (60, 15, 30), PITCH)
design = sdf.box((0, 0, 0), (60, 15, 30))
bore = sdf.cylinder((32.0, 7.5, 17.0), (0, 1, 0), 6.0, 40.0)
support = sdf.box((-5, -5, -5), (1, 20, 35))
pad = sdf.box((55, -5, -5), (65, 20, 3))

problem = sdf.discretize(
    frame,
    design,
    supports=[support],
    loads=[sdf.Load(pad, (0.0, 0.0, -100.0))],
    keep_out=[bore],
)
result = sdf.solve(problem, volfrac=0.3, filter_radius=1.5 * PITCH, maxloop=40)
rho, info = result.density, result.info

body = result.body()
distance = sdf.sample(body, sdf.Frame(np.asarray(frame.origin) - PITCH, PITCH,
                                      tuple(n + 2 for n in frame.counts)))
out = Path.cwd()
io.write_point_map(out / "bracket_density.csv", result.density_field())
io.write_point_map(out / "bracket_sdf.csv", distance)
io.save_npz(out / "bracket_sdf.npz", distance, frame=frame.to_dict())
try:
    io.write_vdb(out / "bracket_sdf.vdb", distance)
except ImportError as exc:
    print(f"OpenVDB output skipped: {exc}")

report = checks.design_report(rho, problem, info)
print(f"{info['stop_reason']} after {info['iterations']} updates, "
      f"{report['material_volume']:.1f} of {report['design_volume']:.1f} {report['units']}^3")
print(f"compliance {result.compliance(210e3):.4g} N mm at E = 210 GPa")
print("topology of the body:", checks.topology(body, frame))
