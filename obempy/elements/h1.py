"""Hierarchical H1 element on the reference triangle (integrated Legendre),
port of the 2D part of elements/H1Element.m."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import sympy as sp

from ..legendre import LegPoly, t, x
from .base import tabulate

__all__ = ["H1Element"]

u, v = sp.symbols("u v")


@lru_cache(maxsize=None)
def _basis(degree):
    leg = LegPoly().compute_polynomials(degree + 2)
    p = degree
    N = [1 - u - v, u, v]

    def edge(i, a, b):
        # legIntS(i+2) in MATLAB with x = b - a, t = a + b
        return leg.legIntS[i + 1].subs({x: b - a, t: a + b}, simultaneous=True)

    ke = [(0, 1), (0, 2), (1, 2)]
    E = [edge(i, N[a], N[b]) for i in range(p - 1) for a, b in ke]
    # triangular index range: (p-1)(p-2)/2 independent bubbles. H1Element.m
    # loops j = 0:p-3 here, which is the same for p <= 3 but gives linearly
    # dependent interior functions for p >= 4.
    I = [
        edge(i, N[0], N[1]) * N[2] * leg.leg[j].subs(x, 2 * N[2] - 1)
        for i in range(p - 2)
        for j in range(p - 2 - i)
    ]
    phi = [sp.expand(f) for f in N + E + I]
    f = sp.lambdify((u, v), phi, "numpy")
    return phi, f


class H1Element:
    """H1 conforming element of polynomial degree ``degree`` on the triangle.

    Basis order: the 3 vertex functions, the edge functions (degree outer,
    local edge 1-2, 1-3, 2-3 inner), then the interior functions. Edge
    functions of odd degree change sign with the edge direction; the
    boundary operators rely on the node order sorted by
    :meth:`Geometry.create_adjacency`.
    """

    space = "H1"
    fields = ("value",)

    def __init__(self, degree: int = 1):
        if degree < 1:
            raise ValueError("degree must be >= 1")
        self.degree = degree
        self.nodeDOFs = 1
        self.edgeDOFs = degree - 1
        self.interiorDOFs = (degree - 1) * (degree - 2) // 2
        self.DOFsPerElement = 3 + 3 * self.edgeDOFs + self.interiorDOFs
        self.phi_sym, self._phi = _basis(degree)

    def phi(self, X):
        """Basis values at the reference points X (Nq, 2): (Nq, DOFsPerElement)."""
        return tabulate(self._phi, X, (self.DOFsPerElement,))

    def ref_basis(self, X, field="value"):
        """Reference quantity of the basis: (Nq, DOFsPerElement, nc), nc = 1."""
        if field != "value":
            raise ValueError(f"Field '{field}' is not available for H1 elements.")
        return self.phi(X)[:, :, None]
