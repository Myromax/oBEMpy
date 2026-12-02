"""Plane wave scattering by a perfectly conducting sphere (EFIE), port of
BEM/examples/EFIEScatteringSphere.m.

A plane wave E_inc = x_hat exp(1i k z) hits a perfectly conducting sphere of
radius a = 1 with k a = 2. The surface current j solves the EFIE with
Raviart-Thomas (RWG) elements on curved triangles. The bistatic radar cross
section is compared with the Mie series, and the total field
|E_inc + E_s| is plotted in the plane y = 0.
"""

import tempfile
from pathlib import Path

import numpy as np
from _plotting import finish, parser

from obempy import EFIE, Geometry, HDivElement, mie_pec_sphere
from obempy.meshing import sphere_msh


def run(k=2.0, h=2):
    with tempfile.TemporaryDirectory() as tmp:
        mesh = Geometry().load_surface_msh(sphere_msh(Path(tmp) / "sphere.msh", h=h, order=2))
    mesh.create_adjacency()

    def Einc(x):
        return np.array([1.0, 0, 0]) * np.exp(1j * k * x[:, 2:3])

    efie = EFIE(mesh, HDivElement(0), k)
    efie.solve(Einc)
    print(f"Mesh: {mesh.Nint} triangles, {efie.j.size} unknowns")

    # bistatic RCS in the E-plane (phi = 0) and the H-plane (phi = 90)
    th = np.linspace(0, np.pi, 181)
    rcs_E = efie.rcs(np.column_stack([np.sin(th), 0 * th, np.cos(th)]))
    rcs_H = efie.rcs(np.column_stack([0 * th, np.sin(th), np.cos(th)]))
    S1, S2 = mie_pec_sphere(k, th)
    mie_E = 4 * np.pi * np.abs(S2) ** 2 / k**2
    mie_H = 4 * np.pi * np.abs(S1) ** 2 / k**2
    print(f"Backscattering RCS: {rcs_E[-1] / np.pi:.4f} pi a^2 (Mie {mie_E[-1] / np.pi:.4f} pi a^2)")
    return dict(k=k, efie=efie, Einc=Einc, th=th, rcs_E=rcs_E, rcs_H=rcs_H, mie_E=mie_E, mie_H=mie_H)


def plot(res):
    import matplotlib.pyplot as plt

    th, k = np.degrees(res["th"]), res["k"]
    f1, ax = plt.subplots(figsize=(8, 5))
    db = lambda s: 10 * np.log10(s / np.pi)
    ax.plot(th, db(res["rcs_E"]), "b-", label="E-plane, EFIE")
    ax.plot(th, db(res["mie_E"]), "b--", label="E-plane, Mie")
    ax.plot(th, db(res["rcs_H"]), "r-", label="H-plane, EFIE")
    ax.plot(th, db(res["mie_H"]), "r--", label="H-plane, Mie")
    ax.set(xlim=(0, 180), xlabel="scattering angle θ in degrees", ylabel="σ / (π a²) in dB",
           title=f"Bistatic RCS of a PEC sphere, ka = {k:g}")
    ax.grid(True)
    ax.legend(loc="upper center")

    # total field in the plane y = 0 on a polar grid from r = 1.03: closer to
    # the surface the quadrature of the field evaluation is not accurate
    R, T = np.meshgrid(np.linspace(1.03, 4.3, 110), np.linspace(0, 2 * np.pi, 241))
    X, Z = R * np.sin(T), R * np.cos(T)
    P = np.column_stack([X.ravel(), np.zeros(X.size), Z.ravel()])
    Etot = res["Einc"](P) + res["efie"].scattered_field(P)
    Emag = np.linalg.norm(Etot, axis=1).reshape(X.shape)
    f2, ax = plt.subplots(figsize=(7, 6))
    pc = ax.pcolormesh(X, Z, Emag, shading="gouraud")
    ax.add_patch(plt.Circle((0, 0), 1, color="0.6"))
    ax.set(aspect="equal", xlabel="x", ylabel="z", title="|E_inc + E_s| in the plane y = 0 (wave travels in +z)")
    f2.colorbar(pc, label="|E|")
    return {"efie_rcs": f1, "efie_total_field": f2}


if __name__ == "__main__":
    ap = parser(__doc__.splitlines()[0])
    ap.add_argument("--k", type=float, default=2.0, help="wavenumber (k a < 2.744)")
    ap.add_argument("--h", type=int, default=2, help="refinement level")
    args = ap.parse_args()
    res = run(args.k, args.h)
    if not args.no_plot:
        finish(plot(res), args.out)
