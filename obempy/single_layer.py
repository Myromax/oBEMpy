"""Laplace single layer operator, port of SingleLayer.m."""

import numpy as np

from .boundary_operator import BoundaryOperator
from .quadrature import triangle_rule

__all__ = ["SingleLayer"]

_CHUNK = 2_000_000


class SingleLayer(BoundaryOperator):
    """Galerkin matrix of the Laplace single layer potential

    V[i, j] = int_G int_G f_i(x) f_j(y) / (4 pi |x - y|) ds_y ds_x

    Example::

        mesh = Geometry().load_surface_msh("sphere.msh")
        sl = SingleLayer(mesh, H1Element(1))
        V = sl.assemble()
        sigma = np.linalg.solve(V, sl.load_vector(g))
    """

    def __init__(self, mesh, fe, field="value"):
        super().__init__(mesh, fe, field)
        self.V = None

    def assemble(self):
        """Assemble (and store) the single layer matrix V."""
        self.V = self.assemble_matrix()
        return self.V

    def kernel(self, d, nx=None, ny=None):
        """1 / (4 pi |x - y|) (symmetric)."""
        G = 1 / (4 * np.pi * np.sqrt(np.einsum("...i,...i->...", d, d)))
        return G, G

    def _sources(self, sigma, order):
        order = order or 4 + max(self.fe.degree, 1)
        X, W = triangle_rule(order)
        y, _, _ = self.geometry(self._all(), X)
        fJ = self.density_times_J(sigma, X) * W[None, :, None]  # (Nint, Nq, m)
        return y.reshape(-1, 3), fJ.reshape(-1, fJ.shape[2])

    def potential(self, sigma, x, order=None):
        """u(x) = int_G sigma(y) / (4 pi |x - y|) ds_y at points x (N, 3) away
        from G: (N,), or (N, 3) for vector fields. order: Gauss points per
        direction of the triangle rule (default 4 + p)."""
        y, f = self._sources(sigma, order)
        x = np.atleast_2d(x)
        u = np.zeros((x.shape[0], f.shape[1]), dtype=f.dtype)
        step = max(1, _CHUNK // y.shape[0])
        for s in range(0, x.shape[0], step):
            r = np.linalg.norm(x[s : s + step, None, :] - y[None], axis=2)
            u[s : s + step] = (1 / (4 * np.pi * r)) @ f
        return u[:, 0] if u.shape[1] == 1 else u

    def grad_potential(self, sigma, x, order=None):
        """grad u(x) = -int_G sigma(y) (x - y) / (4 pi |x - y|^3) ds_y (N, 3),
        e.g. E = -grad u. Scalar densities only."""
        y, f = self._sources(sigma, order)
        if f.shape[1] != 1:
            raise ValueError("Only for scalar densities.")
        x = np.atleast_2d(x)
        g = np.zeros((x.shape[0], 3), dtype=f.dtype)
        step = max(1, _CHUNK // y.shape[0])
        for s in range(0, x.shape[0], step):
            d = x[s : s + step, None, :] - y[None]
            k = f[:, 0] / (4 * np.pi * np.linalg.norm(d, axis=2) ** 3)
            g[s : s + step] = -np.einsum("nyd,ny->nd", d, k)
        return g
