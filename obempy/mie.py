"""Mie series of a perfectly conducting sphere, port of tools/miePECSphere.m."""

import numpy as np
from scipy.special import spherical_jn, spherical_yn

__all__ = ["mie_pec_sphere"]


def mie_pec_sphere(ka, theta, nmax=None):
    """Scattering amplitudes (S1, S2) of a perfectly conducting sphere for
    the size parameter ka and scattering angles theta, following Bohren &
    Huffman (exp(-1i omega t)). For E_inc = x_hat exp(1i k z) the far field
    is E_s = exp(1i k r)/r F with

        F_theta =  1i/k cos(phi) S2(theta),
        F_phi   = -1i/k sin(phi) S1(theta).

    PEC limit: a_n = psi_n'(ka)/xi_n'(ka), b_n = psi_n(ka)/xi_n(ka) with the
    Riccati-Bessel functions psi_n = x j_n, xi_n = x h_n.
    """
    if nmax is None:
        nmax = int(np.ceil(ka + 4 * ka ** (1 / 3) + 10))
    n = np.arange(1, nmax + 1)
    x = ka
    jn = lambda m: spherical_jn(m, x)
    hn = lambda m: spherical_jn(m, x) + 1j * spherical_yn(m, x)
    psi, xi = x * jn(n), x * hn(n)
    dpsi = x * jn(n - 1) - n * jn(n)
    dxi = x * hn(n - 1) - n * hn(n)
    a, b = dpsi / dxi, psi / xi

    mu = np.cos(np.atleast_1d(theta))
    pin = np.zeros((nmax, mu.size))
    tau = np.zeros((nmax, mu.size))
    pin[0] = 1
    tau[0] = mu
    if nmax > 1:
        pin[1] = 3 * mu
        tau[1] = 2 * mu * pin[1] - 3 * pin[0]
    for m in range(3, nmax + 1):
        pin[m - 1] = (2 * m - 1) / (m - 1) * mu * pin[m - 2] - m / (m - 1) * pin[m - 3]
        tau[m - 1] = m * mu * pin[m - 1] - (m + 1) * pin[m - 2]
    c = ((2 * n + 1) / (n * (n + 1)))[:, None]
    S1 = np.sum(c * (a[:, None] * pin + b[:, None] * tau), axis=0)
    S2 = np.sum(c * (a[:, None] * tau + b[:, None] * pin), axis=0)
    return S1, S2
