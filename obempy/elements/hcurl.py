"""H(curl) element on the reference triangle following Zaglmayr, port of
the 2D part of elements/HCurlElement.m."""

from __future__ import annotations

from functools import lru_cache

import sympy as sp

from ..legendre import LegPoly, t, x
from .base import tabulate

__all__ = ["HCurlElement"]

u, v = sp.symbols("u v")


def _grad(f):
    return sp.Matrix([sp.diff(f, u), sp.diff(f, v)])


@lru_cache(maxsize=None)
def _basis(degree):
    """Zaglmayr basis of degree p (full P_p^2 for p >= 1, Nedelec I for p = 0)
    and its scalar curl d N_v/du - d N_u/dv, in the order of HCurlElement.m:
    Whitney functions of the edges 1-2, 1-3, 2-3, the gradients of the edge
    functions (degree outer, edge inner), then the interior functions."""
    p = degree
    leg = LegPoly().compute_polynomials(p + 2)
    l = [1 - u - v, u, v]
    ke = [(0, 1), (0, 2), (1, 2)]

    def legIntS(i, a, b):
        # legIntS(i+2) in MATLAB with x = a - b, t = a + b
        return leg.legIntS[i + 1].subs({x: a - b, t: a + b}, simultaneous=True)

    N = [l[b] * _grad(l[a]) - l[a] * _grad(l[b]) for a, b in ke]
    N += [_grad(legIntS(i, l[a], l[b])) for i in range(p) for a, b in ke]
    n_edge = len(N)
    for i in range(p - 1):
        for j in range(p - i - 1):
            m = legIntS(i, l[1], l[0])
            n = l[2] * leg.leg[j].subs(x, 2 * l[2] - 1)
            N.append(_grad(m) * n + m * _grad(n))
            N.append(_grad(m) * n - m * _grad(n))
            if i == 0:
                N.append((_grad(l[0]) * l[1] - l[0] * _grad(l[1])) * n)
    N = [f.applyfunc(sp.expand) for f in N]
    curl = [sp.expand(sp.diff(f[1], u) - sp.diff(f[0], v)) for f in N]
    comps = [[f[c] for f in N] for c in range(2)]  # 2 x nb
    return (sp.lambdify((u, v), comps, "numpy"), sp.lambdify((u, v), curl, "numpy"),
            len(N), n_edge // 3)


class HCurlElement:
    """H(curl) conforming element of degree ``degree`` >= 0 on the triangle.

    p = 0: lowest-order Nedelec (Whitney) element, one DOF per edge;
    p >= 1: full polynomial space P_p^2 with p + 1 DOFs per edge and
    (p - 1)(p + 1) interior DOFs. Fields: 'value' (mapped with the
    covariant Piola transform) and 'curl' (surface curl n . curl).
    """

    space = "HCurl"
    fields = ("value", "curl")

    def __init__(self, degree: int = 0):
        if degree < 0:
            raise ValueError("degree must be >= 0")
        self.degree = degree
        self._N, self._curl, nb, ne = _basis(degree)
        self.nodeDOFs = 0
        self.edgeDOFs = ne
        self.DOFsPerElement = nb
        self.interiorDOFs = nb - 3 * ne

    def N(self, X):
        """Reference basis at the points X (Nq, 2): (Nq, DOFsPerElement, 2)."""
        return tabulate(self._N, X, (2, self.DOFsPerElement)).transpose(0, 2, 1)

    def curlN(self, X):
        """Reference curl at X: (Nq, DOFsPerElement)."""
        return tabulate(self._curl, X, (self.DOFsPerElement,))

    def ref_basis(self, X, field="value"):
        """(Nq, DOFsPerElement, nc): nc = 2 for 'value', 1 for 'curl'."""
        if field == "value":
            return self.N(X)
        if field == "curl":
            return self.curlN(X)[:, :, None]
        raise ValueError(f"Field '{field}' is not available for HCurl elements.")
