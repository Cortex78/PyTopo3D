"""
Filter utilities for 3D topology optimization.

This module contains functions for building spatial density filters.
"""

from typing import Optional, Tuple, Union

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree  # Import cKDTree

# Check if CuPy is available for GPU acceleration
try:
    import cupy as cp
    import cupyx.scipy.sparse as cusp

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False


def build_filter(
    nelx: int,
    nely: int,
    nelz: int,
    rmin: float,
    active: Optional[np.ndarray] = None,
    *,
    chunk: int = 2**25,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    Build the symmetric linear density filter from Euclidean distances.

    Parameters
    ----------
    nelx, nely, nelz : int
        Number of elements in x, y, z directions.
    rmin : float
        Filter radius.
    active : ndarray of bool, shape (nely, nelx, nelz), optional
        Cells that can hold material. When given, H keeps only the entries
        whose row and column are both active, so excluded cells cost no
        storage. H keeps its full (nele, nele) shape with empty rows and
        columns for excluded cells. Hs is still the row sum over every
        neighbour in the box, active or not, so that H @ x / Hs is unchanged
        for any x that is zero on excluded cells. Excluded rows get Hs = 1.
    chunk : int
        Number of candidate (row, offset) pairs handled at once by the
        active-cell builder, which bounds its working memory.

    Returns
    -------
    tuple
        (H, Hs) - filter matrix (CSR format) and row sums for normalization.
    """
    if not np.isfinite(rmin) or rmin <= 0:
        raise ValueError("rmin must be finite and positive")
    if active is not None:
        return _active_filter(nelx, nely, nelz, rmin, active, chunk)

    # Rows use the same y-fastest order as x.ravel(order="F").
    centers = np.indices((nelz, nelx, nely)).reshape(3, -1).T
    tree = cKDTree(centers)
    H = tree.sparse_distance_matrix(tree, rmin, output_type="coo_matrix")
    # Keep zero distances until after weighting, including the exact diagonal.
    H.data = rmin - H.data
    H.eliminate_zeros()
    H = H.tocsr()
    return H, np.asarray(H.sum(axis=1)).ravel()


def _stencil(nely: int, nelx: int, rmin: float):
    """Offsets within rmin of a cell and their hat weights rmin - distance.

    Offsets are sorted by their linear F-order step, so the columns of every
    row come out ascending. The distance of integer offsets is computed as in
    the k-d tree path, the square root of an exact integer sum of squares.
    """
    reach = int(np.ceil(rmin))
    span = np.arange(-reach, reach + 1)
    dy, dx, dz = (a.ravel() for a in np.meshgrid(span, span, span, indexing="ij"))
    weight = rmin - np.sqrt((dx * dx + dy * dy + dz * dz).astype(float))
    keep = weight > 0
    dy, dx, dz, weight = dy[keep], dx[keep], dz[keep], weight[keep]
    step = dy + nely * (dx + nelx * dz)
    order = np.argsort(step, kind="stable")
    return dy[order], dx[order], dz[order], step[order], weight[order]


def _active_filter(nelx, nely, nelz, rmin, active, chunk):
    """Exact filter restricted to active rows and columns, built in row blocks.

    Two passes over blocks of active rows: the first counts the kept entries
    of each row, the second fills preallocated CSR arrays. The working memory
    is a few bytes per candidate pair of one block on top of the result.
    """
    shape = (nely, nelx, nelz)
    active = np.asarray(active)
    if active.shape != shape or active.dtype != bool:
        raise ValueError(f"active must be a boolean array of shape {shape}")
    nele = nelx * nely * nelz
    flat = active.ravel(order="F")
    cells = np.flatnonzero(flat)
    dy, dx, dz, step, weight = _stencil(nely, nelx, rmin)
    rows = max(1, int(chunk) // max(1, step.size))
    total = cells.size * step.size
    index = np.int32 if nele < 2**31 and total < 2**31 else np.int64

    def blocks():
        for start in range(0, cells.size, rows):
            block = cells[start:start + rows]
            y = block % nely
            x = (block // nely) % nelx
            z = block // (nely * nelx)
            inside = (
                ((y[:, None] + dy) >= 0) & ((y[:, None] + dy) < nely)
                & ((x[:, None] + dx) >= 0) & ((x[:, None] + dx) < nelx)
                & ((z[:, None] + dz) >= 0) & ((z[:, None] + dz) < nelz)
            )
            column = block[:, None] + step
            column[~inside] = 0
            keep = inside & flat[column]
            yield start, block, inside, column, keep

    counts = np.zeros(nele, dtype=np.int64)
    Hs = np.ones(nele)
    for _, block, inside, _, keep in blocks():
        counts[block] = keep.sum(axis=1)
        Hs[block] = np.where(inside, weight, 0.0).sum(axis=1)
    indptr = np.zeros(nele + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    nnz = int(indptr[-1])
    if nnz >= 2**31:
        index = np.int64
    indices = np.empty(nnz, dtype=index)
    data = np.empty(nnz)
    for start, block, _, column, keep in blocks():
        lo = indptr[block[0]]
        hi = indptr[block[-1] + 1]
        indices[lo:hi] = column[keep]
        data[lo:hi] = np.broadcast_to(weight, keep.shape)[keep]
    H = sp.csr_matrix((data, indices, indptr.astype(index)), shape=(nele, nele), copy=False)
    H.has_sorted_indices = True
    return H, Hs


def apply_filter(
    H: Union[sp.csr_matrix, "cusp.csr_matrix"],
    x: Union[np.ndarray, "cp.ndarray"],
    Hs: Union[np.ndarray, "cp.ndarray"],
    shape: Tuple[int, int, int],
    use_gpu: bool = False,
) -> Union[np.ndarray, "cp.ndarray"]:
    """
    Apply density filter to an array (either on CPU or GPU).

    Parameters
    ----------
    H : scipy.sparse.csr_matrix or cupyx.scipy.sparse.csr_matrix
        Filter matrix
    x : ndarray or cupy.ndarray
        Density array to filter (3D array)
    Hs : ndarray or cupy.ndarray
        Row sums for normalization
    shape : tuple(int, int, int)
        Shape of the 3D array (nely, nelx, nelz)
    use_gpu : bool
        Whether to use GPU acceleration if available

    Returns
    -------
    ndarray or cupy.ndarray
        Filtered density array with the same shape as input, returns same type as input
    """
    gpu = HAS_CUPY and (
        use_gpu
        or isinstance(x, cp.ndarray)
        or isinstance(H, cusp.csr_matrix)
        or isinstance(Hs, cp.ndarray)
    )
    if gpu:
        matrix = H if isinstance(H, cusp.csr_matrix) else cusp.csr_matrix(H)
        result = (matrix @ cp.asarray(x).ravel(order="F")) / cp.asarray(Hs)
        if not use_gpu and not isinstance(x, cp.ndarray):
            result = cp.asnumpy(result)
    else:
        result = (H @ x.ravel(order="F")) / Hs
    return result.reshape(shape, order="F")
