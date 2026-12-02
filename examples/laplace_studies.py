"""h, p and geometry-order studies of the indirect single layer formulation,
ports of BEM/tests/sphereOrder.m, sphereCurved.m and torusTest.m.

Interior Dirichlet problem for the Laplace equation,

    V sigma = g on G,   u(x) = int_G sigma(y) / (4 pi |x - y|) ds_y,

with g = u on G_h. u is harmonic inside any surface around the body, so
errU (max error of u at interior points) is the pure discretisation error.

order   unit sphere, flat triangles, p = 1..3 on fixed meshes.
        u = x^2 - y^2 + z, exact density on the sphere
        sigma = 3 z + 5 (x^2 - y^2). errS (L2 error against it at the radial
        projection) is for reference only: the exact density on the flat
        surface differs from the sphere density; p >= 2 resolves this, so
        errS levels off at the geometry error.
curved  unit sphere, geometry order o = 1..3 combined with p = 1..3; also
        errC, the relative error of the capacity int_G sigma for u = 1
        against 4 pi (contains the geometry error).
torus   major radius 1, minor radius 0.4 (curved everywhere, non-convex,
        genus 1), u = 1/|x| + x y; errArea is the relative area error of G_h.

    python laplace_studies.py order|curved|torus [--levels 1 2] [--out figs]
"""

import tempfile
import time
from pathlib import Path

import numpy as np
from _plotting import finish, parser

from obempy import Geometry, H1Element, SingleLayer
from obempy.meshing import sphere_msh, torus_msh
from obempy.quadrature import triangle_rule

X0_SPHERE = np.array([[0, 0, 0], [0.3, 0.2, -0.1], [0.5, 0, 0], [0, -0.6, 0.3]], dtype=float)
# interior points of the torus, 0.15 to 0.4 away from the surface
X0_TORUS = np.array([[1, 0, 0], [0, -1.2, 0.1], [-0.7, -0.7, -0.15], [0.5, 0.75, 0.2], [-1.25, 0, 0]])


def u_sphere(x):
    return x[:, 0] ** 2 - x[:, 1] ** 2 + x[:, 2]


def sigma_sphere(x):
    return 3 * x[:, 2] + 5 * (x[:, 0] ** 2 - x[:, 1] ** 2)


def u_torus(x):
    return 1 / np.linalg.norm(x, axis=1) + x[:, 0] * x[:, 1]


def l2_error(sl, sigma, exact):
    """L2(G_h) error of sigma against exact at the radial projection."""
    X, W = triangle_rule(4 + sl.fe.degree)
    y, J, _ = sl.geometry(sl._all(), X)
    f = sl.evaluate(sigma, X)
    yp = (y / np.linalg.norm(y, axis=2, keepdims=True)).reshape(-1, 3)
    return np.sqrt(np.sum(W * (f - exact(yp).reshape(f.shape)) ** 2 * J))


def hmax(mesh):
    return np.linalg.norm(mesh.co[mesh.ed[:, 0]] - mesh.co[mesh.ed[:, 1]], axis=1).max()


def solve(mesh, p, u, x0):
    t0 = time.perf_counter()
    sl = SingleLayer(mesh, H1Element(p))
    V = sl.assemble()
    sigma = np.linalg.solve(V, sl.load_vector(u))
    return sl, V, sigma, np.abs(sl.potential(sigma, x0) - u(x0)).max(), time.perf_counter() - t0


def load(make, tmp, h, o):
    mesh = Geometry().load_surface_msh(make(Path(tmp) / "mesh.msh", h=h, order=o))
    mesh.create_adjacency()
    return mesh


def table(rows, cols):
    print("  ".join(f"{c:>9}" for c in cols))
    for r in rows:
        print("  ".join(f"{r[c]:9d}" if isinstance(r[c], (int, np.integer)) else f"{r[c]:9.2e}" for c in cols))


def rates(rows, keys, err="errU"):
    """Convergence rates in hmax for every group of equal keys."""
    for r in rows:
        prev = [q for q in rows if all(q[k] == r[k] for k in keys) and q["h"] == r["h"] - 1]
        r["rate"] = np.log(prev[0][err] / r[err]) / np.log(prev[0]["hmax"] / r["hmax"]) if prev else np.nan


def study_order(levels=(1, 2, 3), ps=(1, 2, 3)):
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for h in levels:
            mesh = load(sphere_msh, tmp, h, 1)
            for p in ps:
                sl, _, sigma, errU, t = solve(mesh, p, u_sphere, X0_SPHERE)
                rows.append(dict(h=h, p=p, Nint=mesh.Nint, Ndof=sl.Ndof, errU=errU,
                                 errS=l2_error(sl, sigma, sigma_sphere), time=t))
    table(rows, ["h", "p", "Nint", "Ndof", "errU", "errS", "time"])
    return rows


def study_curved(levels=(1, 2, 3), os=(1, 2, 3), ps=(1, 2, 3)):
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for h in levels:
            for o in os:
                mesh = load(sphere_msh, tmp, h, o)
                for p in ps:
                    sl, V, sigma, errU, t = solve(mesh, p, u_sphere, X0_SPHERE)
                    b1 = sl.load_vector(lambda x: np.ones(len(x)))
                    C = b1 @ np.linalg.solve(V, b1)
                    rows.append(dict(h=h, o=o, p=p, Nint=mesh.Nint, Ndof=sl.Ndof, errU=errU,
                                     errS=l2_error(sl, sigma, sigma_sphere),
                                     errC=abs(C - 4 * np.pi) / (4 * np.pi), time=t))
    table(rows, ["h", "o", "p", "Nint", "Ndof", "errU", "errS", "errC", "time"])
    return rows


def study_torus(levels=(1, 2, 3), os=(1, 2, 3), ps=(1, 2, 3), R=1.0, r=0.4):
    rows = []
    area = 4 * np.pi**2 * R * r
    X, W = triangle_rule(10)
    with tempfile.TemporaryDirectory() as tmp:
        for o in os:
            for h in levels:
                mesh = load(lambda path, h, order: torus_msh(path, h, order, R, r), tmp, h, o)
                for p in ps:
                    sl, _, _, errU, t = solve(mesh, p, u_torus, X0_TORUS)
                    _, J, _ = sl.geometry(sl._all(), X)
                    rows.append(dict(o=o, p=p, h=h, Nint=mesh.Nint, Ndof=sl.Ndof, hmax=hmax(mesh),
                                     errArea=abs((J * W).sum() - area) / area, errU=errU, time=t))
    rates(rows, ["o", "p"])
    rows.sort(key=lambda q: (q["o"], q["p"], q["h"]))
    table(rows, ["o", "p", "h", "Nint", "Ndof", "hmax", "errArea", "errU", "rate", "time"])
    return rows


def plot(study, rows):
    import matplotlib.pyplot as plt

    if study == "order":
        fig, ax = plt.subplots()
        for h in sorted({r["h"] for r in rows}):
            rr = [r for r in rows if r["h"] == h]
            ax.loglog([r["Ndof"] for r in rr], [r["errU"] for r in rr], "o-", label=f"h = {h}, p = 1..{rr[-1]['p']}")
        ax.set(xlabel="number of DOFs", ylabel="max |u - u_h| at interior points", title="Unit ball, u = x² - y² + z")
        ax.grid(True, which="both")
        ax.legend()
        return {"sphere_order": fig}
    if study == "curved":
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, err in zip(axs, ["errU", "errS", "errC"]):
            for o in sorted({r["o"] for r in rows}):
                for p in sorted({r["p"] for r in rows}):
                    rr = [r for r in rows if r["o"] == o and r["p"] == p]
                    ax.loglog([r["Ndof"] for r in rr], [r[err] for r in rr], "o-", label=f"o = {o}, p = {p}")
            ax.set(xlabel="number of DOFs", title=err)
            ax.grid(True, which="both")
        axs[-1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
        return {"sphere_curved": fig}
    os = sorted({r["o"] for r in rows})
    fig, axs = plt.subplots(1, len(os), figsize=(5 * len(os), 4.5), squeeze=False)
    for ax, o in zip(axs[0], os):
        for p in sorted({r["p"] for r in rows}):
            rr = [r for r in rows if r["o"] == o and r["p"] == p]
            ax.loglog([r["Ndof"] for r in rr], [r["errU"] for r in rr], "o-", label=f"p = {p}")
        ax.set(xlabel="number of DOFs", ylabel="max |u - u_h| at interior points", title=f"geometry order o = {o}")
        ax.grid(True, which="both")
        ax.legend()
    return {"torus": fig}


STUDIES = {"order": study_order, "curved": study_curved, "torus": study_torus}

if __name__ == "__main__":
    ap = parser(__doc__.splitlines()[0])
    ap.add_argument("study", choices=STUDIES)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3], help="refinement levels h")
    args = ap.parse_args()
    rows = STUDIES[args.study](levels=tuple(args.levels))
    if not args.no_plot:
        finish(plot(args.study, rows), args.out)
