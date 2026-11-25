"""H(curl) and H(div) elements in the boundary operators (covariant /
contravariant Piola transforms on the surface), port of
BEM/tests/vectorSpacesTest.m."""

import numpy as np
import pytest

from obempy import DoubleLayer, HCurlElement, HDivElement, SingleLayer

SPACES = {"HCurl": HCurlElement, "HDiv": HDivElement}


@pytest.mark.parametrize("p", [0, 1, 2, 3])
def test_element_basis(p):
    hc, hd = HCurlElement(p), HDivElement(p)
    assert hc.DOFsPerElement == (3 if p == 0 else (p + 1) * (p + 2)) and hc.edgeDOFs == p + 1
    X = np.random.default_rng(1).random((40, 2)) / 2
    N = hc.N(X)
    assert np.linalg.matrix_rank(N.transpose(1, 0, 2).reshape(hc.DOFsPerElement, -1)) == hc.DOFsPerElement
    # rotation (n1, n2) -> (n2, -n1), div = curl
    assert np.allclose(hd.N(X)[:, :, 0], N[:, :, 1]) and np.allclose(hd.N(X)[:, :, 1], -N[:, :, 0])
    assert np.allclose(hd.divN(X), hc.curlN(X))
    # curl by finite differences
    e = 1e-6
    du = (hc.N(X + [e, 0]) - hc.N(X - [e, 0])) / (2 * e)
    dv = (hc.N(X + [0, e]) - hc.N(X - [0, e])) / (2 * e)
    assert np.allclose(du[:, :, 1] - dv[:, :, 0], hc.curlN(X), atol=1e-6)
    # Whitney function of edge 1-2 has unit tangential moment along it
    s = np.linspace(0, 1, 5)
    Xe = np.column_stack([s, 0 * s])
    assert np.allclose(hc.N(Xe)[:, 0] @ [1, 0], -1)


def _edge_point(E, pq, s, ds):
    """Reference point at parameter s on the edge pq (global nodes) of the
    element with nodes E, and two neighbouring points along the edge."""
    lam = np.zeros(3)
    lam[E == pq[0]] = 1 - s
    lam[E == pq[1]] = s
    d = np.zeros(3)
    d[E == pq[0]] = -ds
    d[E == pq[1]] = ds
    X = lam[1:]
    return X[None], (X + d[1:])[None], (X - d[1:])[None]


@pytest.mark.parametrize("space", ["HCurl", "HDiv"])
@pytest.mark.parametrize("p", [0, 2])
@pytest.mark.parametrize("surface", ["sphere_o2", "box"])
def test_conformity(sphere, box, space, p, surface):
    # tangential components (HCurl) / normal fluxes v.(t x n) through the
    # edges (HDiv) agree on both sides of every edge
    mesh = sphere(1, 2) if surface == "sphere_o2" else box(1, 1)
    op = SingleLayer(mesh, SPACES[space](p))
    sig = np.random.default_rng(3).standard_normal(op.Ndof)
    jump = size = 0
    for e in range(mesh.Ned):
        val = np.zeros((2, 3))
        for side in range(2):
            t = mesh.ed2el[e, side : side + 1]
            for i, s in enumerate((0.2, 0.5, 0.8)):
                X, Xp, Xm = _edge_point(mesh.el[t[0]], mesh.ed[e], s, 1e-6)
                F, J, _, n = op.frame(t, X)
                v = F[0, 0] @ (op.fe.ref_basis(X)[0].T @ sig[op.dofs[t[0]]]) / J[0, 0]
                tg = op.geometry(t, Xp)[0][0, 0] - op.geometry(t, Xm)[0][0, 0]
                tg /= np.linalg.norm(tg)
                val[side, i] = v @ tg if space == "HCurl" else v @ np.cross(tg, n[0, 0])
        jump = max(jump, np.abs(np.diff(val, axis=0)).max())
        size = max(size, np.abs(val).max())
    assert jump / size < 1e-7


def _w1(x):  # grad_G z on the unit sphere, div_G w1 = -2z
    n = x / np.linalg.norm(x, axis=1, keepdims=True)
    return np.array([0, 0, 1.0]) - n * n[:, 2:3]


def _w2(x):  # n x grad_G z = (y, -x, 0), curl_G w2 = -2z
    n = x / np.linalg.norm(x, axis=1, keepdims=True)
    return np.cross(n, [0, 0, 1.0])


# spherical harmonics of degree l are eigenfunctions of V (1/(2l+1)) and
# K (-1/(2(2l+1))), applied to the components of w1, w2
CASES = [("HDiv", "value", SingleLayer, _w1, 88 * np.pi / 45),
         ("HDiv", "div", SingleLayer, _w1, 16 * np.pi / 9),
         ("HDiv", "value", DoubleLayer, _w1, -44 * np.pi / 45),
         ("HCurl", "value", SingleLayer, _w2, 8 * np.pi / 9),
         ("HCurl", "curl", SingleLayer, _w2, 16 * np.pi / 9),
         ("HCurl", "value", DoubleLayer, _w2, -4 * np.pi / 9)]


@pytest.mark.parametrize("space,field,Op,w,exact", CASES)
def test_sphere_operators(sphere, space, field, Op, w, exact):
    # w_h' A w_h with the L2 projection w_h of w; MATLAB: relErr 1.0e-3 (h=1)
    # and 8e-5 to 1.2e-4 (h=2) for k = 0, curved sphere
    err = []
    for h in (1, 2):
        mesh = sphere(h, 2)
        fe = SPACES[space](0)
        pv = SingleLayer(mesh, fe)
        wh = np.linalg.solve(pv.mass().toarray(), pv.load_vector(w))
        E = wh @ Op(mesh, fe, field).assemble() @ wh
        err.append(abs(E - exact) / abs(exact))
    assert err[0] < 1.5e-3 and err[1] < 2e-4 and err[1] < err[0] / 5
