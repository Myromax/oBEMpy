import numpy as np
import pytest

from obempy.lagrange import lagrange_triangle


@pytest.mark.parametrize("order", [1, 2, 3])
def test_topology(sphere, order):
    m = sphere(1, order)
    assert m.geoOrder == order and m.elGeo.shape[1] == {1: 3, 2: 6, 3: 10}[order]
    assert m.Nco - m.Ned + m.Nint == 2  # Euler characteristic of the sphere
    assert np.all(np.diff(m.el, axis=1) > 0)  # sorted nodes
    n_pairs = len(m.ed2el) + len(m.node2el) + len(m.disj)
    assert n_pairs == m.Nint * (m.Nint - 1) // 2
    assert np.all(m.ed2el[:, 0] < m.ed2el[:, 1]) and np.all(m.disj[:, 0] < m.disj[:, 1])
    assert list(m.parts) == ["Sphere"] and m.part_elements("Sphere").size == m.Nint


@pytest.mark.parametrize("order", [1, 2, 3])
def test_outer_normals_and_curved_nodes(sphere, order):
    m = sphere(1, order)
    # all geometry nodes lie on the unit sphere (also after the permutation
    # of elGeo in create_adjacency)
    assert np.allclose(np.linalg.norm(m.co, axis=1), 1)
    X = np.array([[1 / 3, 1 / 3], [0.2, 0.1]])
    N, dN = lagrange_triangle(m.geoOrder, X)
    C = m.co[m.elGeo]
    x = N @ C
    n = np.cross(dN[:, :, 0] @ C, dN[:, :, 1] @ C) * m.elOrient[:, None, None]
    assert np.all(np.sum(x * n, axis=2) > 0)
    # the vertex nodes of elGeo are el
    assert np.array_equal(m.elGeo[:, :3], m.el)


@pytest.mark.parametrize("order", [2, 3])
def test_geo_node_permutation(tmp_path, order):
    # create_adjacency reorders the vertices; the element map must stay the
    # same: x_new(lambda_new) = x_old(lambda_old) with the permuted
    # barycentric coordinates
    from obempy import Geometry
    from obempy.meshing import sphere_msh

    p = sphere_msh(tmp_path / "s.msh", h=1, order=order)
    m = Geometry().load_surface_msh(p)
    el_old, C_old = m.el.copy(), m.co[m.elGeo]
    m.create_adjacency()
    perm = np.argmax(el_old[:, None, :] == m.el[:, :, None], axis=2)  # new k = old perm[k]
    assert not np.all(perm == [0, 1, 2])  # the test needs reordered elements
    lam_new = np.array([0.2, 0.5, 0.3])
    N, _ = lagrange_triangle(order, lam_new[None, 1:])
    x_new = np.einsum("n,tnd->td", N[0], m.co[m.elGeo])
    for t in range(m.Nint):
        lam_old = np.zeros(3)
        lam_old[perm[t]] = lam_new
        No, _ = lagrange_triangle(order, lam_old[None, 1:])
        assert np.allclose(No[0] @ C_old[t], x_new[t])


def test_open_surface_rejected(sphere):
    from obempy import Geometry

    m0 = sphere(1, 1)
    m = Geometry.from_arrays(m0.co[: m0.Nco], m0.el[1:])
    with pytest.raises(ValueError, match="not closed"):
        m.create_adjacency()
