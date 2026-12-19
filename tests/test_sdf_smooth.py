"""Smooth output surface: harmonic fill of held cells and quintic B-spline level set."""

import numpy as np
import pytest

pytest.importorskip("skfmm")

from pytopo3d.sdf import Frame
from pytopo3d.sdf.redistance import distance_from_density, fill_masked, smooth_distance_from_density


def ball_density(frame, radius):
    """Smooth density of a ball, 0.5 on the sphere of the given radius, [y, x, z]."""
    c = frame.centres()                      # [y, x, z, 3]
    r = np.linalg.norm(c - c.reshape(-1, 3).mean(0), axis=-1)
    return 0.5 * (1 - np.tanh((r - radius) / 2.0))


def test_fill_keeps_free_cells_and_is_bounded():
    rng = np.random.default_rng(0)
    rho = rng.random((8, 9, 7))
    fixed = np.zeros(rho.shape, bool)
    fixed[2:5, 3:6, 1:4] = True
    u = fill_masked(rho, fixed)
    assert np.array_equal(u[~fixed], rho[~fixed])
    assert rho[~fixed].min() <= u[fixed].min() and u[fixed].max() <= rho[~fixed].max()


def test_fill_reproduces_a_linear_field():
    y, x, z = np.meshgrid(np.arange(10.0), np.arange(11.0), np.arange(12.0), indexing="ij")
    rho = 0.02 * x + 0.03 * y + 0.01 * z
    fixed = np.zeros(rho.shape, bool)
    fixed[3:7, 3:8, 3:9] = True
    assert np.abs(fill_masked(rho, fixed, tolerance=1e-10, iterations=20000) - rho).max() < 1e-6


def test_smooth_level_set_of_a_ball_is_accurate_and_finer():
    frame = Frame((-20.0, -20.0, -20.0), 2.0, (20, 20, 20))
    rho = ball_density(frame, 11.0)
    smooth = smooth_distance_from_density(rho, frame, spacing=0.5)
    assert smooth.spacing == 0.5
    p = np.array([[11.0, 0, 0], [0, 11.0, 0], [0, 0, -11.0], [7.778, 7.778, 0]])
    assert np.abs(smooth(p)).max() < 0.1
    assert abs(float(smooth(np.zeros((1, 3)))[0]) + 11.0) < 0.3
    lattice = distance_from_density(rho, frame)
    assert np.abs(lattice(p)).max() < 0.3


def test_held_cells_do_not_print_into_the_surface():
    """A block of held cells across a ball's surface: the fill removes most of its bulge.

    The harmonic fill continues the design density but cannot recover the exact
    profile inside the block, so the surface moves less than without the fill,
    not zero.
    """
    frame = Frame((-20.0, -20.0, -20.0), 2.0, (20, 20, 20))
    rho = ball_density(frame, 11.0)
    held = np.zeros(rho.shape, bool)
    held[8:12, 14:17, 8:12] = True           # [y, x, z]: straddles the sphere on +x
    stepped = rho.copy(); stepped[held] = 1.0
    clean = smooth_distance_from_density(rho, frame, spacing=0.5)
    filled = smooth_distance_from_density(stepped, frame, fixed=held, spacing=0.5)
    raw = smooth_distance_from_density(stepped, frame, spacing=0.5)
    p = np.array([[11.0, 0.0, 0.0]])
    bulge_raw = float(clean(p)[0] - raw(p)[0])
    bulge_filled = abs(float(clean(p)[0] - filled(p)[0]))
    assert bulge_raw > 1.0
    assert bulge_filled < 0.5 * bulge_raw


def test_rejects_bad_inputs():
    frame = Frame((0.0, 0.0, 0.0), 1.0, (4, 4, 4))
    with pytest.raises(ValueError):
        smooth_distance_from_density(np.zeros((4, 4, 4)), frame)
    with pytest.raises(ValueError):
        smooth_distance_from_density(np.ones((4, 4, 4)), frame, spacing=0.0)
    with pytest.raises(ValueError):
        fill_masked(np.ones((3, 3, 3)), np.ones((3, 3, 3), bool))
