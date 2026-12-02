"""Convergence of the indirect single layer formulation on the unit sphere,
port of BEM/tests/sphereConvergence.m.

Interior Dirichlet problem for u = x^2 - y^2 + z in the unit ball:
    V sigma = g on G,   u(x) = int_G sigma(y) / (4 pi |x - y|) ds_y.
On the unit sphere the spherical harmonics of degree l are eigenfunctions
of V with eigenvalue 1/(2l+1), so sigma = 3 z + 5 (x^2 - y^2).

errU : max error of u at a few interior points (no geometry error)
errS : L2(G_h) error of sigma at the radial projection (includes the
       geometry error)
"""

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from obempy import Geometry, H1Element, SingleLayer
from obempy.meshing import sphere_msh
from obempy.quadrature import triangle_rule


def u_ex(x):
    return x[:, 0] ** 2 - x[:, 1] ** 2 + x[:, 2]


def sigma_ex(x):
    return 3 * x[:, 2] + 5 * (x[:, 0] ** 2 - x[:, 1] ** 2)


X0 = np.array([[0, 0, 0], [0.3, 0.2, -0.1], [0.5, 0, 0], [0, -0.6, 0.3]], dtype=float)


def l2_error(sl, sigma):
    """L2(G_h) error of sigma against sigma_ex at the radial projection."""
    X, W = triangle_rule(5)
    y, J, _ = sl.geometry(sl._all(), X)
    f = sl.evaluate(sigma, X)
    yp = y / np.linalg.norm(y, axis=2, keepdims=True)
    ex = sigma_ex(yp.reshape(-1, 3)).reshape(f.shape)
    return np.sqrt(np.sum(W * (f - ex) ** 2 * J))


def run(levels=(1, 2, 3), degree=1, geo_order=1, verbose=True):
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for h in levels:
            mesh = Geometry().load_surface_msh(sphere_msh(Path(tmp) / "sphere.msh", h=h, order=geo_order))
            mesh.create_adjacency()
            t0 = time.perf_counter()
            sl = SingleLayer(mesh, H1Element(degree))
            V = sl.assemble()
            sigma = np.linalg.solve(V, sl.load_vector(u_ex))
            t = time.perf_counter() - t0
            hmax = np.linalg.norm(mesh.co[mesh.ed[:, 0]] - mesh.co[mesh.ed[:, 1]], axis=1).max()
            errU = np.abs(sl.potential(sigma, X0) - u_ex(X0)).max()
            rows.append((h, sl.Ndof, hmax, errU, l2_error(sl, sigma), t))
    rows = np.array(rows)
    rate = lambda e: np.r_[np.nan, np.log(e[:-1] / e[1:]) / np.log(rows[:-1, 2] / rows[1:, 2])]
    rU, rS = rate(rows[:, 3]), rate(rows[:, 4])
    if verbose:
        print(f"p = {degree}, geometry order = {geo_order}")
        print(f"{'h':>3} {'Ndof':>6} {'hmax':>8} {'errU':>10} {'rateU':>6} {'errSigma':>10} {'rateS':>6} {'time':>7}")
        for (h, n, hm, eU, eS, t), a, b in zip(rows, rU, rS):
            print(f"{int(h):3d} {int(n):6d} {hm:8.4f} {eU:10.3e} {a:6.2f} {eS:10.3e} {b:6.2f} {t:7.2f}")
    return rows, rU, rS


if __name__ == "__main__":
    levels = tuple(int(a) for a in sys.argv[1:]) or (1, 2, 3)
    run(levels)
