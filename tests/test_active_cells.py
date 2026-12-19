"""Structures over active cells only: same answers as the full box, smaller sizes."""

import numpy as np
import pytest

import pytopo3d.core.optimizer as optimizer
from pytopo3d.utils.assembly import build_force_vector, incident_nodes
from pytopo3d.utils.filter import build_filter

SHAPE = (8, 14, 6)  # (nely, nelx, nelz)
BASE = dict(nelx=14, nely=8, nelz=6, volfrac=0.3, penal=3.0, rmin=2.2, disp_thres=0.5)


def _obstacle():
    mask = np.zeros(SHAPE, dtype=bool)
    mask[2:6, 5:9, 1:5] = True
    return mask


def _occupancy():
    occupancy = np.ones(SHAPE)
    occupancy[:, 5:9, 3:] = 0.0
    occupancy[:, 4, 3:] = 0.4
    return occupancy


def _run(active, monkeypatch, **kwargs):
    monkeypatch.setattr(optimizer, "_ACTIVE_CELLS", active)
    _, history = optimizer.top3d(
        **BASE, maxloop=8, save_history=True, history_frequency=1, **kwargs
    )
    return np.asarray(history["density_history"]), np.asarray(history["compliance_history"])


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(obstacle_mask=_obstacle()),
        dict(obstacle_mask=_obstacle(), preserve_loads=False),
        dict(occupancy=_occupancy()),
        dict(obstacle_mask=_obstacle(), projection=True, continuation_interval=3),
    ],
    ids=["obstacle", "obstacle-no-solid", "occupancy", "projection"],
)
def test_active_cells_match_full_box(kwargs, monkeypatch):
    """Dropping excluded cells removes only their Emin stiffness."""
    full_rho, full_c = _run(False, monkeypatch, **kwargs)
    rho, c = _run(True, monkeypatch, **kwargs)
    # The first state differs only by filter round-off.
    np.testing.assert_allclose(rho[0], full_rho[0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(rho, full_rho, rtol=0, atol=1e-5)
    np.testing.assert_allclose(c, full_c, rtol=1e-5)


def test_no_exclusion_is_unchanged(monkeypatch):
    full_rho, full_c = _run(False, monkeypatch)
    rho, c = _run(True, monkeypatch)
    np.testing.assert_array_equal(rho, full_rho)
    np.testing.assert_array_equal(c, full_c)


def test_active_structure_sizes():
    obstacle = _obstacle()
    obstacle, _, ndof, F, free, fixed = optimizer._boundary(
        14, 8, 6, obstacle, None, None, None
    )
    ev, _ = optimizer._evaluator(SHAPE, 2.2, obstacle, None, ndof, F, free, False)
    active = ~obstacle
    n = int(active.sum())
    assert ev.cells.size == n and ev.edofMat.shape == (n, 24)
    assert ev.dup2uniq.size == 576 * n and ev.dup2uniq.dtype == np.int32
    nodes = np.repeat(incident_nodes(active).ravel(order="F"), 3)
    expected = np.setdiff1d(np.flatnonzero(nodes), fixed)
    np.testing.assert_array_equal(ev.freedofs0, expected)
    assert ev.freedofs0.size < free.size
    # No stiffness row or filter entry touches an excluded cell.
    used = np.unique(ev.K.indices)
    assert nodes[used].all()
    excluded = obstacle.ravel(order="F")
    H = ev.H.tocsc()
    assert ev.H[excluded].nnz == 0 and H[:, excluded].nnz == 0
    full, _ = build_filter(14, 8, 6, 2.2)
    keep = full.toarray()
    keep[excluded] = 0
    keep[:, excluded] = 0
    assert ev.H.nnz == np.count_nonzero(keep)


@pytest.mark.parametrize("grid", [(6, 5, 3), (6, 3, 5), (9, 7, 4), (7, 4, 1)])
@pytest.mark.parametrize("rmin", [1.0, 1.5, 2.5, 3.7])
def test_active_filter_is_the_masked_full_filter(grid, rmin):
    nelx, nely, nelz = grid
    active = np.random.default_rng(1).random((nely, nelx, nelz)) < 0.6
    full, full_sums = build_filter(*grid, rmin)
    H, sums = build_filter(*grid, rmin, active=active, chunk=50)
    flat = active.ravel(order="F")
    expected = full.toarray()
    expected[~flat] = 0
    expected[:, ~flat] = 0
    np.testing.assert_array_equal(H.toarray(), expected)
    # Row sums still count every in-box neighbour, as the full filter does.
    np.testing.assert_allclose(sums[flat], full_sums[flat], rtol=0, atol=1e-12)
    assert np.all(sums[~flat] == 1.0)
    whole, whole_sums = build_filter(*grid, rmin, active=np.ones_like(active))
    np.testing.assert_array_equal(whole.toarray(), full.toarray())
    np.testing.assert_allclose(whole_sums, full_sums, rtol=0, atol=1e-12)


def test_force_vector_matches_element_loop():
    nelx, nely, nelz = 5, 4, 3
    rng = np.random.default_rng(2)
    field = rng.normal(size=(nely, nelx, nelz, 3)) * (rng.random((nely, nelx, nelz, 1)) < 0.4)
    ndof = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)
    expected = np.zeros(ndof)
    for elz in range(nelz):
        for elx in range(nelx):
            for ely in range(nely):
                force = field[ely, elx, elz]
                if not np.any(force):
                    continue
                for dz in (0, 1):
                    for dx in (0, 1):
                        for dy in (0, 1):
                            nid = (ely + dy) + (elx + dx) * (nely + 1) + (elz + dz) * (nelx + 1) * (nely + 1)
                            expected[3 * nid:3 * nid + 3] += force / 8.0
    np.testing.assert_array_equal(build_force_vector(nelx, nely, nelz, ndof, field), expected)
