"""Signed distance fields in, signed distance fields out.

Geometry enters as fields evaluated at world points and leaves as sampled
fields with their world frame. No module in this package builds or reads a
surface mesh; tests/test_sdf.py enforces that.
"""

from pytopo3d.sdf.discretize import Discretization, Load, LoadDensity, discretize, integrate, occupancy
from pytopo3d.sdf.fields import (
    GridField,
    box,
    complement,
    cylinder,
    difference,
    half_space,
    intersection,
    offset,
    sample,
    sphere,
    translate,
    union,
)
from pytopo3d.sdf.frame import Frame
from pytopo3d.sdf.solve import Result, solve

__all__ = [
    "Discretization", "Frame", "GridField", "Load", "LoadDensity", "Result",
    "box", "complement", "cylinder", "difference", "discretize", "half_space",
    "integrate", "intersection", "occupancy", "offset", "sample", "solve", "sphere",
    "translate", "union",
]
