"""Small versions of the h, p and geometry-order studies (BEM/tests
sphereOrder.m, sphereCurved.m, torusTest.m) and of the capacitor example.
Tolerances are about 1.5-2x the observed errors."""

import numpy as np
import pytest

from obempy import H1Element, SingleLayer
from obempy.quadrature import triangle_rule

X0_SPHERE = np.array([[0, 0, 0], [0.3, 0.2, -0.1], [0.5, 0, 0], [0, -0.6, 0.3]], dtype=float)
X0_TORUS = np.array([[1, 0, 0], [0, -1.2, 0.1], [-0.7, -0.7, -0.15], [0.5, 0.75, 0.2], [-1.25, 0, 0]])


def u_sphere(x):
    return x[:, 0] ** 2 - x[:, 1] ** 2 + x[:, 2]


def u_torus(x):
    return 1 / np.linalg.norm(x, axis=1) + x[:, 0] * x[:, 1]


def solve(mesh, p, u, x0):
    sl = SingleLayer(mesh, H1Element(p))
    V = sl.assemble()
    sigma = np.linalg.solve(V, sl.load_vector(u))
    return sl, V, np.abs(sl.potential(sigma, x0) - u(x0)).max()


def test_sphere_order(sphere):
    # observed errU 4.4e-4, 1.2e-4, 1.9e-5 for p = 1, 2, 3 (h = 1)
    err = [solve(sphere(1), p, u_sphere, X0_SPHERE)[2] for p in (1, 2, 3)]
    assert err[0] < 7e-4 and err[1] < 2e-4 and err[2] < 3e-5
    assert err[0] > 2 * err[1] > 4 * err[2]


@pytest.mark.parametrize("order,tol", [(1, 3.5e-2), (2, 4e-4), (3, 1.5e-4)])
def test_sphere_capacity(sphere, order, tol):
    # capacity int_G sigma for u = 1 against 4 pi; observed 2.4e-2 (flat),
    # 2.2e-4 (o = 2), 8.1e-5 (o = 3) at h = 1, p = 1
    sl = SingleLayer(sphere(1, order), H1Element(1))
    b1 = sl.load_vector(lambda x: np.ones(len(x)))
    C = b1 @ np.linalg.solve(sl.assemble(), b1)
    assert abs(C - 4 * np.pi) / (4 * np.pi) < tol


def test_sphere_curved_p2(sphere):
    # curved geometry and p = 2: observed errU 2.0e-7 (o = 2) against 1.2e-4 (flat)
    assert solve(sphere(1, 2), 2, u_sphere, X0_SPHERE)[2] < 5e-7


def test_torus_area(torus):
    # relative area error against 4 pi^2 R r: observed 3.2e-2 (flat), 8.8e-4
    # (o = 2), 1.2e-3 (o = 3) at h = 1
    X, W = triangle_rule(10)
    area = 4 * np.pi**2 * 0.4
    err = {}
    for o in (1, 2, 3):
        m = torus(1, o)
        assert m.Nco - m.Ned + m.Nint == 0  # genus 1
        _, J, _ = SingleLayer(m, H1Element(1)).geometry(np.arange(m.Nint), X)
        err[o] = abs((J * W).sum() - area) / area
    assert err[1] < 5e-2 and err[2] < 1.5e-3 and err[3] < 2e-3


def test_torus_convergence(torus):
    # observed errU (o = 2): p = 1: 2.2e-3 (h = 1), 2.7e-5 (h = 2); p = 2: 2.7e-5 (h = 1)
    e1 = solve(torus(1, 2), 1, u_torus, X0_TORUS)[2]
    e2 = solve(torus(2, 2), 1, u_torus, X0_TORUS)[2]
    e1p2 = solve(torus(1, 2), 2, u_torus, X0_TORUS)[2]
    assert e1 < 4e-3 and e2 < 5e-5 and e1p2 < 5e-5
    # flat triangles: observed 6.9e-3 (p = 1, h = 1)
    assert solve(torus(1, 1), 1, u_torus, X0_TORUS)[2] < 1e-2


def test_capacitor(capacitor):
    # two separate surfaces; MATLAB CapacitorExample3d gives Q = -+5.7082e-12 C,
    # C = 1.1416e-12 F and |E| = 174.1 V/m in the centre (h = 1)
    m = capacitor(1)
    assert set(m.parts) == {"LeftPlate", "RightPlate"}
    sl = SingleLayer(m, H1Element(1))
    V = sl.assemble()
    left, right = m.part_elements("LeftPlate"), m.part_elements("RightPlate")
    u = np.zeros(m.Nint)
    u[left], u[right] = -2.5, 2.5
    sigma = np.linalg.solve(V, sl.load_vector(u))
    eps = 8.8541878128e-12 * 4
    b = [sl.load_vector(np.isin(np.arange(m.Nint), part).astype(float)) for part in (left, right)]
    Q = eps * np.array([bk @ sigma for bk in b])
    Cm = np.array([[eps * b[i] @ np.linalg.solve(V, b[k]) for k in range(2)] for i in range(2)])
    C = (Cm[0, 0] * Cm[1, 1] - Cm[0, 1] * Cm[1, 0]) / Cm.sum()
    E = np.linalg.norm(sl.grad_potential(sigma, np.array([[0.01, 0.005, 0.005]]), 8))
    assert Q[0] == pytest.approx(-Q[1], rel=1e-6)
    assert Q[1] == pytest.approx(5.7082e-12, rel=2e-3)
    assert C == pytest.approx(1.1416e-12, rel=2e-3)
    assert E == pytest.approx(174.1, rel=2e-3)
    # outer normals on both plates: positive volume per plate
    _, _, N = sl.geometry(np.arange(m.Nint), np.array([[1 / 3, 1 / 3]]))
    x, _, _ = sl.geometry(np.arange(m.Nint), np.array([[1 / 3, 1 / 3]]))
    for part in (left, right):
        c = x[part, 0].mean(axis=0)
        assert np.all(np.sum((x[part, 0] - c) * N[part, 0], axis=1) > 0)
