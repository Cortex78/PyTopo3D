"""Assemble and solve the same masked SIMP problem on NumPy and CuPy."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from pytopo3d.core.compliance import element_compliance


class ComplianceEvaluator:
    """Assemble, solve, and return ``(c, dc, dv)`` on the selected array backend.

    Static problem data (element stiffness, the CSR scatter map and its preallocated
    structure, loads, supports, the density filter, and the obstacle mask) is built once
    and held. ``evaluate`` is then called per iteration with the current physical density
    and penalization.

    ``cells``, if given, lists the F-order indices of the active elements. Then
    ``edofMat`` and ``dup2uniq`` cover those elements only, the stiffness is
    assembled from them alone, and excluded elements carry no energy.
    """

    def __init__(
        self,
        *,
        KE: np.ndarray,
        dup2uniq: np.ndarray,
        K: sp.csr_matrix,
        freedofs0: np.ndarray,
        F: np.ndarray,
        ndof: int,
        solver_func,
        edofMat: np.ndarray,
        shape: tuple[int, int, int],  # (nely, nelx, nelz) -- y first, per the array layout
        H: sp.csr_matrix,
        Hs: np.ndarray,
        obstacle_mask: np.ndarray,
        E0: float = 1.0,
        Emin: float = 1e-9,
        weights=None,
        xp=np,
        cells=None,
    ) -> None:
        self.xp = xp
        self.KE = KE
        self.dup2uniq = dup2uniq
        self.K = K
        self.freedofs0 = freedofs0
        self.F = F
        self.ndof = ndof
        self.solver_func = solver_func
        self.edofMat = edofMat
        self.shape = shape
        self.H = H
        self.Hs = Hs
        self.obstacle_mask = obstacle_mask
        self.E0 = E0
        self.Emin = Emin
        # Material fraction of each cell (finite cell method), or None for full cells.
        self.weights = weights
        # F-order indices of the assembled elements, or None for every element.
        self.cells = cells

    def _adjoint(self, field):
        """Pull a physical derivative back through M D^-1 H M."""
        field[self.obstacle_mask] = 0.0
        gradient = (self.H.T @ (field.ravel(order="F") / self.Hs)).reshape(self.shape, order="F")
        gradient[self.obstacle_mask] = 0.0
        return gradient

    def evaluate(self, xPhys, penal: float, projection_derivative=None):
        """Return compliance and derivatives with respect to the design variables."""
        xp = self.xp
        delta = self.E0 - self.Emin
        if self.weights is None:
            modulus = self.Emin + delta * xPhys**penal
        else:
            modulus = self.Emin + delta * self.weights * xPhys**penal
        stiffness = modulus.ravel(order="F")
        if self.cells is not None:
            stiffness = stiffness[self.cells]
        values = xp.kron(stiffness, self.KE.ravel())
        self.K.data.fill(0)
        xp.add.at(self.K.data, self.dup2uniq, values)
        free = self.freedofs0
        Kff = self.K[free, :][:, free]
        rhs = self.F[free]
        try:
            uf = self.solver_func(Kff, rhs)
        except Exception as exc:
            # Backends such as PyPardiso define their own exception types.
            # Keep the cause and let top3d attach the last saved snapshots.
            raise RuntimeError(f"Linear solve failed: {exc}") from exc
        # Check the true residual even if the iterative solver reported success.
        scale = xp.max(xp.abs(rhs))
        residual = float(xp.linalg.norm((Kff @ uf - rhs) / scale) / xp.linalg.norm(rhs / scale))
        self.residual = residual
        if not np.isfinite(residual) or residual > 1e-4:
            raise RuntimeError(f"Linear solve failed: relative residual {residual:.3g}")
        u = xp.zeros(self.ndof)
        u[free] = uf
        energy = element_compliance(u, self.edofMat, self.KE)
        if self.cells is not None:
            full = xp.zeros(modulus.size)
            full[self.cells] = energy
            energy = full
        energy = energy.reshape(self.shape, order="F")
        c = float((modulus * energy).sum())
        if not np.isfinite(c) or c <= 0:
            raise RuntimeError(f"Invalid compliance: {c}. Check boundary conditions and rescale extreme loads.")
        dc = -penal * delta * xPhys ** (penal - 1) * energy
        if self.weights is not None:
            dc *= self.weights
        if projection_derivative is None:
            dv = xp.ones_like(xPhys) if self.weights is None else self.weights.copy()
        elif self.weights is not None:
            dc *= projection_derivative
            dv = self.weights * projection_derivative
        else:
            dc *= projection_derivative
            dv = projection_derivative.copy()
        return c, self._adjoint(dc), self._adjoint(dv)
