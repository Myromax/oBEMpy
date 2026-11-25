"""Laplace double layer operator, port of DoubleLayer.m."""

import numpy as np

from .boundary_operator import BoundaryOperator
from .quadrature import triangle_rule

__all__ = ["DoubleLayer"]

_CHUNK = 2_000_000


class DoubleLayer(BoundaryOperator):
    """Galerkin matrix of the Laplace double layer potential

    K[i, j] = int_G int_G f_i(x) dG/dn_y(x, y) f_j(y) ds_y ds_x,
    dG/dn_y = (x - y) . n_y / (4 pi |x - y|^3)

    with the outer normal n_y (from ``mesh.elOrient``). Interior trace of
    the double layer potential: (-1/2 + K), exterior: (1/2 + K). The
    interior Dirichlet problem with g = u on G gives the Neumann data
    t = du/dn from V t = (M/2 + K) g.
    """

    symmetric = False
    needs_normals = True

    def __init__(self, mesh, fe, field="value"):
        super().__init__(mesh, fe, field)
        self.K = None

    def assemble(self):
        """Assemble (and store) the double layer matrix K."""
        self.K = self.assemble_matrix()
        return self.K

    def kernel(self, d, nx, ny):
        """G1 = (x-y).n_y / (4 pi r^3) and the swapped G2 = (y-x).n_x / (4 pi r^3)."""
        r3 = 4 * np.pi * np.linalg.norm(d, axis=-1) ** 3
        return np.sum(d * ny, axis=-1) / r3, -np.sum(d * nx, axis=-1) / r3

    def potential(self, g, x, order=None):
        """(W g)(x) = int_G (x-y).n_y / (4 pi |x-y|^3) g(y) ds_y at points x
        (N, 3) away from G: (N,), or (N, 3) for vector fields."""
        order = order or 4 + max(self.fe.degree, 1)
        X, W = triangle_rule(order)
        _, _, y, n = self.frame(self._all(), X)
        f = (self.density_times_J(g, X) * W[None, :, None])
        y, n = y.reshape(-1, 3), n.reshape(-1, 3)
        f = f.reshape(y.shape[0], -1)
        x = np.atleast_2d(x)
        u = np.zeros((x.shape[0], f.shape[1]), dtype=f.dtype)
        step = max(1, _CHUNK // y.shape[0])
        for s in range(0, x.shape[0], step):
            d = x[s : s + step, None, :] - y[None]
            k = np.sum(d * n[None], axis=2) / (4 * np.pi * np.linalg.norm(d, axis=2) ** 3)
            u[s : s + step] = k @ f
        return u[:, 0] if u.shape[1] == 1 else u
