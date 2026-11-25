"""Helmholtz single layer operator, port of HelmholtzSingleLayer.m."""

import numpy as np

from .single_layer import SingleLayer

__all__ = ["HelmholtzSingleLayer"]

_CHUNK = 2_000_000


class HelmholtzSingleLayer(SingleLayer):
    """Galerkin matrix of the Helmholtz single layer

    V[i, j] = int_G int_G f_i(x) . f_j(y) G_k(x, y) ds_y ds_x,
    G_k = exp(1i k |x - y|) / (4 pi |x - y|)

    (time dependence exp(-1i omega t)). The Sauter-Schwab quadrature treats
    the 1/r singularity; (exp(1i k r) - 1)/r is smooth. For k = 0 this is
    :class:`SingleLayer`.
    """

    def __init__(self, mesh, fe, k, field="value"):
        self.k = k
        super().__init__(mesh, fe, field)

    def kernel(self, d, nx=None, ny=None):
        """exp(1i k r) / (4 pi r) (symmetric)."""
        r = np.sqrt(np.einsum("...i,...i->...", d, d))
        G = np.exp(1j * self.k * r) / (4 * np.pi * r)
        return G, G

    def potential(self, sigma, x, order=None):
        """u(x) = int_G G_k(x, y) sigma(y) ds_y at points x (N, 3) away from G:
        (N,), or (N, 3) for vector fields."""
        y, f = self._sources(sigma, order)
        x = np.atleast_2d(x)
        u = np.zeros((x.shape[0], f.shape[1]), dtype=complex)
        step = max(1, _CHUNK // y.shape[0])
        for s in range(0, x.shape[0], step):
            r = np.linalg.norm(x[s : s + step, None, :] - y[None], axis=2)
            u[s : s + step] = (np.exp(1j * self.k * r) / (4 * np.pi * r)) @ f
        return u[:, 0] if u.shape[1] == 1 else u

    def grad_potential(self, sigma, x, order=None):
        """grad u(x) = int_G (1i k r - 1) exp(1i k r) / (4 pi r^3) (x - y)
        sigma(y) ds_y (N, 3), scalar densities only."""
        y, f = self._sources(sigma, order)
        if f.shape[1] != 1:
            raise ValueError("Only for scalar densities.")
        x = np.atleast_2d(x)
        g = np.zeros((x.shape[0], 3), dtype=complex)
        step = max(1, _CHUNK // y.shape[0])
        for s in range(0, x.shape[0], step):
            d = x[s : s + step, None, :] - y[None]
            r = np.linalg.norm(d, axis=2)
            kr = (1j * self.k * r - 1) * np.exp(1j * self.k * r) / (4 * np.pi * r**3) * f[:, 0]
            g[s : s + step] = np.einsum("nyd,ny->nd", d, kr)
        return g
