"""Plane wave scattering by a perfectly conducting unit sphere with the EFIE,
compared with the Mie series (port of BEM/tests/efieTest.m).

errF  : relative L2 error of the complex far field in the E-plane (F_theta)
        and the H-plane (F_phi)
errB  : relative error of the backscattering RCS
errIn : max |E_s + E_inc| inside the sphere (extinction theorem)

k stays below the first interior resonance (k a = 2.744). Element orders:
0 = Raviart-Thomas (RWG), 1 = BDM1, 2 = BDM2; BDM1 has piecewise constant
divergences like RT0 and is not more accurate.
"""

import tempfile
import time
from pathlib import Path

import numpy as np

from obempy import EFIE, Geometry, HDivElement, mie_pec_sphere
from obempy.meshing import sphere_msh

TH = np.linspace(0, np.pi, 37)
DIR_E = np.column_stack([np.sin(TH), 0 * TH, np.cos(TH)])
TH_E = np.column_stack([np.cos(TH), 0 * TH, -np.sin(TH)])
DIR_H = np.column_stack([0 * TH, np.sin(TH), np.cos(TH)])
PH_H = np.tile([-1.0, 0, 0], (TH.size, 1))
X_IN = np.array([[0, 0, 0], [0.3, -0.2, 0.1], [-0.4, 0.1, 0.5], [0, 0.6, -0.3]])


def run(cfg=((1, 2, 0), (2, 2, 0), (2, 2, 1), (2, 2, 2))):
    print(f"{'o':>2} {'k':>3} {'p':>2} {'h':>2} {'Nint':>5} {'Ndof':>5} {'errF':>9} {'errB':>9} {'errIn':>9} {'time':>6}")
    with tempfile.TemporaryDirectory() as tmp:
        for o, k, p in cfg:
            S1, S2 = mie_pec_sphere(k, TH)
            _, Sb = mie_pec_sphere(k, np.pi)
            sb = 4 * np.pi * abs(Sb[0]) ** 2 / k**2
            for h in ((1, 2, 3) if p == 0 else (1, 2)):
                mesh = Geometry().load_surface_msh(sphere_msh(Path(tmp) / "s.msh", h=h, order=o))
                mesh.create_adjacency()
                t0 = time.perf_counter()
                efie = EFIE(mesh, HDivElement(p), k)
                efie.solve(lambda x: np.array([1.0, 0, 0]) * np.exp(1j * k * x[:, 2:3]))
                t = time.perf_counter() - t0
                FE = np.sum(efie.far_field(DIR_E) * TH_E, axis=1)
                FH = np.sum(efie.far_field(DIR_H) * PH_H, axis=1)
                errF = np.linalg.norm(np.r_[FE - 1j / k * S2, FH + 1j / k * S1]) / np.linalg.norm(np.r_[S2, S1] / k)
                errB = abs(efie.rcs(np.array([[0, 0, -1.0]]))[0] - sb) / sb
                Einc = np.array([1.0, 0, 0]) * np.exp(1j * k * X_IN[:, 2:3])
                errIn = np.linalg.norm(efie.scattered_field(X_IN) + Einc, axis=1).max()
                print(f"{o:2d} {k:3g} {p:2d} {h:2d} {mesh.Nint:5d} {efie.j.size:5d} "
                      f"{errF:9.2e} {errB:9.2e} {errIn:9.2e} {t:6.2f}")


if __name__ == "__main__":
    run()
