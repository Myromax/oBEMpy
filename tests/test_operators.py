import numpy as np
import pytest

from obempy import DoubleLayer, H1Element, SingleLayer
from obempy.quadrature import triangle_rule

X0 = np.array([[0, 0, 0], [0.3, 0.2, -0.1], [0.5, 0, 0], [0, -0.6, 0.3]], dtype=float)


def u_ex(x):
    return x[:, 0] ** 2 - x[:, 1] ** 2 + x[:, 2]


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_h1_element(p):
    fe = H1Element(p)
    assert fe.DOFsPerElement == (p + 1) * (p + 2) // 2
    X, _ = triangle_rule(p + 2)
    B = fe.phi(X)
    assert np.allclose(B[:, :3].sum(axis=1), 1)
    assert np.linalg.matrix_rank(B) == fe.DOFsPerElement  # independent (also p >= 4)


@pytest.mark.parametrize("p", [1, 2])
def test_single_layer_symmetric_positive(sphere, p):
    V = SingleLayer(sphere(1), H1Element(p)).assemble()
    assert np.allclose(V, V.T, rtol=0, atol=1e-14 * np.abs(V).max())
    assert np.linalg.eigvalsh(V).min() > 0


def test_single_layer_convergence(sphere):
    err, hmax = [], []
    for h in (1, 2):
        m = sphere(h)
        sl = SingleLayer(m, H1Element(1))
        sigma = np.linalg.solve(sl.assemble(), sl.load_vector(u_ex))
        err.append(np.abs(sl.potential(sigma, X0) - u_ex(X0)).max())
        hmax.append(np.linalg.norm(m.co[m.ed[:, 0]] - m.co[m.ed[:, 1]], axis=1).max())
    assert err[0] < 1e-3 and err[1] < 2e-4
    assert np.log(err[0] / err[1]) / np.log(hmax[0] / hmax[1]) > 2.5


def test_single_layer_sphere_eigenvalue(sphere):
    # on the unit sphere V Y_l = Y_l / (2l+1); for l = 0 the potential of
    # sigma = 1 is 1 inside (up to geometry error)
    m = sphere(1, 2)
    sl = SingleLayer(m, H1Element(2))
    one = np.r_[np.ones(m.Nco), np.zeros(sl.Ndof - m.Nco)]
    assert np.allclose(sl.potential(one, X0), 1, atol=1e-3)
    g = sl.grad_potential(one, X0)
    assert np.abs(g).max() < 1e-3


@pytest.mark.parametrize("order,p", [(1, 1), (1, 3), (2, 2)])
def test_double_layer_gauss(sphere, order, p):
    # int_G dG/dn_y ds_y = -1/2 on G, so K 1 = -M 1 / 2
    m = sphere(1, order)
    dl = DoubleLayer(m, H1Element(p))
    K, M = dl.assemble(), dl.mass()
    one = np.r_[np.ones(m.Nco), np.zeros(dl.Ndof - m.Nco)]
    assert np.linalg.norm(K @ one + M @ one / 2) / np.linalg.norm(M @ one / 2) < 1e-4
    # outside the potential of g = 1 vanishes, inside it is -1
    assert np.allclose(dl.potential(one, X0), -1, atol=1e-3)
    assert np.allclose(dl.potential(one, np.array([[2.0, 0.5, 0]])), 0, atol=1e-4)


def test_direct_formulation(sphere):
    m = sphere(2, 2)
    fe = H1Element(2)
    sl, dl = SingleLayer(m, fe), DoubleLayer(m, fe)
    V, K, M = sl.assemble(), dl.assemble(), dl.mass().toarray()
    g = np.linalg.solve(M, dl.load_vector(u_ex))
    t = np.linalg.solve(V, (M / 2 + K) @ g)
    u = sl.potential(t, X0) - dl.potential(g, X0)
    assert np.abs(u - u_ex(X0)).max() < 1e-3


def test_operator_geometry_and_basis(sphere):
    from obempy import HDivElement

    m = sphere(1, 2)
    X = np.array([[0.2, 0.3], [1 / 3, 1 / 3]])
    sl = SingleLayer(m, H1Element(2))
    x, J, N = sl.geometry(np.arange(m.Nint), X)
    _, J2, x2, n = sl.frame(np.arange(m.Nint), X)
    assert np.allclose(x, x2) and np.allclose(J, J2) and np.allclose(N, n * J[:, :, None])
    assert np.allclose(np.linalg.norm(N, axis=2), J)
    assert np.all(np.sum(x * N, axis=2) > 0)  # outer normal on the sphere
    assert sl.basis(X).shape == (2, 6) and sl.ref_basis(X).shape == (2, 6, 1)
    hd = SingleLayer(m, HDivElement(1))
    assert hd.basis(X).shape == (2, 6, 2)
    assert SingleLayer(m, HDivElement(1), "div").basis(X).shape == (2, 6)
