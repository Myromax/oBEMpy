"""EFIE: plane wave scattering by a perfectly conducting unit sphere against
the Mie series, port of BEM/tests/efieTest.m."""

import numpy as np
import pytest

from obempy import EFIE, HDivElement, HelmholtzSingleLayer, SingleLayer, mie_pec_sphere

TH = np.linspace(0, np.pi, 37)
DIR_E = np.column_stack([np.sin(TH), 0 * TH, np.cos(TH)])  # E-plane directions
TH_E = np.column_stack([np.cos(TH), 0 * TH, -np.sin(TH)])  # theta unit vectors
DIR_H = np.column_stack([0 * TH, np.sin(TH), np.cos(TH)])  # H-plane directions
PH_H = np.tile([-1.0, 0, 0], (TH.size, 1))  # phi unit vectors
X_IN = np.array([[0, 0, 0], [0.3, -0.2, 0.1], [-0.4, 0.1, 0.5], [0, 0.6, -0.3]])


def test_mie_small_sphere():
    # Rayleigh limit of a PEC sphere: backscattering RCS 9 pi a^2 (ka)^4
    k = 0.01
    _, S2 = mie_pec_sphere(k, np.pi)
    assert 4 * np.pi * abs(S2[0]) ** 2 / k**2 / (9 * np.pi * k**4) == pytest.approx(1, rel=1e-3)


def test_helmholtz_k0_is_laplace(sphere):
    from obempy import H1Element

    m = sphere(1)
    V0 = SingleLayer(m, H1Element(1)).assemble()
    Vk = HelmholtzSingleLayer(m, H1Element(1), 1e-9).assemble()
    assert np.allclose(Vk.real, V0, rtol=0, atol=1e-12) and np.abs(Vk.imag).max() < 1e-9


# observed (errF, errB, errIn): (4.3e-3, 9.7e-3, 5.7e-3), (5.8e-4, 1.1e-3, 7.5e-4),
# (6.1e-4, 2.5e-3, 9.6e-5)
@pytest.mark.parametrize("h,order,p,tol", [(1, 2, 0, 0.02), (2, 2, 0, 3e-3), (1, 2, 2, 5e-3)])
def test_efie_sphere(sphere, h, order, p, tol):
    k = 2.0
    S1, S2 = mie_pec_sphere(k, TH)
    _, Sb = mie_pec_sphere(k, np.pi)
    efie = EFIE(sphere(h, order), HDivElement(p), k)
    efie.solve(lambda x: np.array([1.0, 0, 0]) * np.exp(1j * k * x[:, 2:3]))
    FE = np.sum(efie.far_field(DIR_E) * TH_E, axis=1)
    FH = np.sum(efie.far_field(DIR_H) * PH_H, axis=1)
    errF = np.linalg.norm(np.r_[FE - 1j / k * S2, FH + 1j / k * S1]) / np.linalg.norm(np.r_[S2, S1] / k)
    sb = 4 * np.pi * abs(Sb[0]) ** 2 / k**2
    errB = abs(efie.rcs(np.array([[0, 0, -1.0]]))[0] - sb) / sb
    # extinction theorem: the total field vanishes inside
    Einc = np.array([1.0, 0, 0]) * np.exp(1j * k * X_IN[:, 2:3])
    errIn = np.linalg.norm(efie.scattered_field(X_IN) + Einc, axis=1).max()
    assert errF < tol and errB < tol and errIn < tol


def test_efie_needs_hdiv(sphere):
    from obempy import HCurlElement

    with pytest.raises(TypeError):
        EFIE(sphere(1), HCurlElement(0), 1.0)
