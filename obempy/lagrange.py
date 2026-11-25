"""Lagrange geometry shape functions on the reference triangle, port of
tools/lagrangeTriangle.m."""

from functools import lru_cache

import numpy as np

__all__ = ["lagrange_nodes", "lagrange_triangle"]

# gmsh node ordering of msh types 2, 9, 21: the 3 vertices, then the edge
# nodes of edge 1-2, 2-3, 3-1 (each from its first to its second vertex),
# then the interior nodes
_NODES = {
    1: [[0, 0], [1, 0], [0, 1]],
    2: [[0, 0], [1, 0], [0, 1], [1 / 2, 0], [1 / 2, 1 / 2], [0, 1 / 2]],
    3: [[0, 0], [1, 0], [0, 1], [1 / 3, 0], [2 / 3, 0], [2 / 3, 1 / 3],
        [1 / 3, 2 / 3], [0, 2 / 3], [0, 1 / 3], [1 / 3, 1 / 3]],
}


def lagrange_nodes(g):
    """Reference node coordinates (nN, 2) of geometry order ``g`` (1..3)."""
    if g not in _NODES:
        raise ValueError(f"Geometry order {g} not supported.")
    return np.array(_NODES[g], dtype=float)


@lru_cache(maxsize=None)
def _monomials(g):
    a = np.concatenate([d - np.arange(d + 1) for d in range(g + 1)])
    b = np.concatenate([np.arange(d + 1) for d in range(g + 1)])
    B = lagrange_nodes(g)
    Minv = np.linalg.inv(B[:, [0]] ** a * B[:, [1]] ** b)
    return a, b, Minv


def lagrange_triangle(g, X):
    """Shape functions ``N`` (Nq, nN) and derivatives ``dN`` (Nq, nN, 2),
    d/du and d/dv, of geometry order ``g`` at the reference points X (Nq, 2)."""
    a, b, Minv = _monomials(g)
    u = np.asarray(X, dtype=float)[:, [0]]
    v = np.asarray(X, dtype=float)[:, [1]]
    N = (u**a * v**b) @ Minv
    du = (a * u ** np.maximum(a - 1, 0) * v**b) @ Minv
    dv = (u**a * b * v ** np.maximum(b - 1, 0)) @ Minv
    return N, np.stack([du, dv], axis=2)
