from math import factorial

import numpy as np
import pytest

from obempy.lagrange import lagrange_nodes, lagrange_triangle
from obempy.quadrature import gauss_simplex, simplex_rule, tensor_quad, triangle_rule


def monomials(deg):
    return [(a, d - a) for d in range(deg + 1) for a in range(d + 1)]


def exact(a, b):
    # int_T u^a v^b = a! b! / (a + b + 2)!
    return factorial(a) * factorial(b) / factorial(a + b + 2)


@pytest.mark.parametrize("deg", range(1, 13))
def test_gauss_simplex_exact(deg):
    W, X = gauss_simplex(deg)
    assert np.all(X >= -1e-14) and np.all(X.sum(axis=1) <= 1 + 1e-14)
    for a, b in monomials(deg):
        assert W @ (X[:, 0] ** a * X[:, 1] ** b) == pytest.approx(exact(a, b), rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("n", [1, 3, 6])
def test_triangle_rule_exact(n):
    X, W = triangle_rule(n)
    for a, b in monomials(2 * n - 2):
        assert W @ (X[:, 0] ** a * X[:, 1] ** b) == pytest.approx(exact(a, b), rel=1e-12)


@pytest.mark.parametrize("deg", [5, 7, 10])
def test_simplex_rule(deg):
    X, W = simplex_rule(deg)
    for a, b in monomials(deg):
        assert W @ (X[:, 0] ** a * X[:, 1] ** b) == pytest.approx(exact(a, b), rel=1e-12)


def test_tensor_quad():
    w, l = tensor_quad(4, 3)
    assert l.shape == (81, 4) and w.sum() == pytest.approx(1)
    # first coordinate runs fastest (MATLAB ndgrid + (:))
    assert l[1, 0] != l[0, 0] and l[1, 1] == l[0, 1]
    assert w @ (l[:, 0] ** 5 * l[:, 3] ** 2) == pytest.approx(1 / 18)


@pytest.mark.parametrize("g", [1, 2, 3])
def test_lagrange(g):
    B = lagrange_nodes(g)
    N, dN = lagrange_triangle(g, B)
    assert np.allclose(N, np.eye(len(B)))
    X = np.random.default_rng(0).random((7, 2)) / 2
    N, dN = lagrange_triangle(g, X)
    assert np.allclose(N.sum(axis=1), 1) and np.allclose(dN.sum(axis=1), 0)
    assert np.allclose(N @ B, X)  # reproduces linear functions
