"""3D plate capacitor, port of BEM/examples/CapacitorExample3d.m.

BEM version of the oFEM capacitor example: two conducting plates
(0.01 x 0.01, distance 0.02) are held at -2.5 V and +2.5 V, the 5 V of the
oFEM example split symmetrically around the potential at infinity. A
single dielectric fills all of space, so the field also spreads around the
plates. The potential is a single layer potential

    u(x) = int_G sigma(y) / (4 pi |x - y|) ds_y,   V sigma = u on G,

with sigma = q / epsilon the surface charge density divided by the
permittivity.
"""

import tempfile
from pathlib import Path

import numpy as np
from _plotting import finish, parser

from obempy import Geometry, H1Element, SingleLayer
from obempy.meshing import capacitor_msh

EPS0 = 8.8541878128e-12  # vacuum permittivity in F/m


def run(h=1, eps_r=4.0):
    with tempfile.TemporaryDirectory() as tmp:
        mesh = Geometry().load_surface_msh(capacitor_msh(Path(tmp) / "capacitor.msh", h=h))
    mesh.create_adjacency()
    epsilon = EPS0 * eps_r  # e.g. glass

    sl = SingleLayer(mesh, H1Element(1))
    V = sl.assemble()

    # boundary conditions: potentials of the plates (per element)
    left, right = mesh.part_elements("LeftPlate"), mesh.part_elements("RightPlate")
    u_plates = np.zeros(mesh.Nint)
    u_plates[left], u_plates[right] = -2.5, 2.5
    sigma = np.linalg.solve(V, sl.load_vector(u_plates))

    # b[k] @ sigma is the integral of sigma over plate k
    b = [sl.load_vector(np.isin(np.arange(mesh.Nint), part).astype(float)) for part in (left, right)]
    Q = epsilon * np.array([bk @ sigma for bk in b])
    # Maxwell capacitance matrix: 1 V on one plate, 0 V on the other
    Cm = np.array([[epsilon * b[i] @ np.linalg.solve(V, b[k]) for k in range(2)] for i in range(2)])
    # capacitance between the plates of the isolated capacitor
    C = (Cm[0, 0] * Cm[1, 1] - Cm[0, 1] * Cm[1, 0]) / Cm.sum()
    Cpp = epsilon * 0.01 * 0.01 / 0.02  # parallel plate formula, no fringe field
    Ec = -sl.grad_potential(sigma, np.array([[0.01, 0.005, 0.005]]), 8)[0]

    print(f"Mesh: {mesh.Nint} triangles, {sl.Ndof} unknowns")
    print(f"Charges: left plate {Q[0]:.4e} C, right plate {Q[1]:.4e} C")
    print(f"Capacitance: {C:.4e} F (parallel plate formula: {Cpp:.4e} F)")
    print(f"Field in the centre between the plates: |E| = {np.linalg.norm(Ec):.1f} V/m "
          f"(uniform field 5 V/0.02 m = 250 V/m)")
    return dict(sl=sl, sigma=sigma, Q=Q, C=C, Cm=Cm, E_centre=Ec)


def plot(res):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle

    sl, sigma = res["sl"], res["sigma"]
    X, Y = np.meshgrid(np.linspace(-0.01, 0.031, 165), np.linspace(-0.01, 0.02, 121))
    P = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, 0.005)])
    U = sl.potential(sigma, P, 8).reshape(X.shape)
    E = -sl.grad_potential(sigma, P, 8)  # E = -grad u
    Ex, Ey = E[:, 0].reshape(X.shape), E[:, 1].reshape(X.shape)
    Emag = np.linalg.norm(E, axis=1).reshape(X.shape)
    in_plate = (((X >= -0.001) & (X <= 0)) | ((X >= 0.02) & (X <= 0.021))) & (Y >= 0) & (Y <= 0.01)
    Emag[in_plate] = np.nan  # E = 0 inside the conductors

    def plates(ax):
        for x in (-0.001, 0.02):
            ax.add_patch(Rectangle((x, 0), 0.001, 0.01, color="0.6"))
        ax.set(xlabel="x in m", ylabel="y in m", aspect="equal")

    f1, ax = plt.subplots(figsize=(8, 6))
    # points very close to the plates overshoot slightly (quadrature)
    cf = ax.contourf(X, Y, np.clip(U, -2.5, 2.5), 40)
    cs = ax.contour(X, Y, U, np.arange(-2, 2.5, 0.5), colors="k", linewidths=0.8)
    ax.clabel(cs, fmt="%.1f")
    plates(ax)
    f1.colorbar(cf, label="potential in V")
    ax.set_title("Potential in the plane z = 0.005")

    f2, ax = plt.subplots(figsize=(8, 6))
    cf = ax.contourf(X, Y, np.clip(Emag, 20, 5000), np.geomspace(20, 5000, 41), norm=LogNorm())
    ax.streamplot(X, Y, Ex, Ey, color="w", density=1.5, linewidth=0.7)
    plates(ax)
    f2.colorbar(cf, label="|E| in V/m", ticks=[20, 50, 100, 200, 500, 1000, 2000, 5000])
    ax.set_title("Electric field in the plane z = 0.005 (field lines: in-plane E)")
    return {"capacitor_potential": f1, "capacitor_field": f2}


if __name__ == "__main__":
    ap = parser(__doc__.splitlines()[0])
    ap.add_argument("--h", type=int, default=1, help="refinement level")
    args = ap.parse_args()
    res = run(args.h)
    if not args.no_plot:
        finish(plot(res), args.out)
