"""Electric field integral equation for perfect conductors, port of EFIE.m."""

import numpy as np

from .elements import HDivElement
from .helmholtz_single_layer import HelmholtzSingleLayer
from .quadrature import triangle_rule

__all__ = ["EFIE"]


class EFIE:
    """EFIE for perfectly conducting bodies.

    Time-harmonic fields with exp(-1i omega t), wavenumber k and impedance
    eta = sqrt(mu/epsilon) of the surrounding medium. The scattered field of
    the surface current j is

        E_s = 1i k eta (A + grad(Phi) / k^2),
        A = int_G G_k j ds,  Phi = int_G G_k div_G j ds.

    n x (E_inc + E_s) = 0 on G, tested with v in H(div), gives

        1i k eta (<V_k j, v> - <V_k div j, div v> / k^2) = -<E_inc, v>.

    The EFIE has spurious resonances at the interior (cavity) resonances of
    the body, e.g. k a = 2.744, 3.870, 4.493 for a sphere of radius a.

    Example::

        efie = EFIE(mesh, HDivElement(0), k)
        efie.solve(lambda x: np.array([1, 0, 0]) * np.exp(1j * k * x[:, 2:3]))
        F = efie.far_field(directions)
    """

    def __init__(self, mesh, fe, k, eta=376.730313668):
        if not isinstance(fe, HDivElement):
            raise TypeError("The EFIE needs an H(div) element.")
        self.mesh, self.fe, self.k, self.eta = mesh, fe, k, eta
        self.Va = HelmholtzSingleLayer(mesh, fe, k, "value")
        self.Vd = HelmholtzSingleLayer(mesh, fe, k, "div")
        self.Z = None
        self.j = None

    def assemble(self):
        """System matrix Z = 1i k eta (Va - Vd / k^2)."""
        self.Z = 1j * self.k * self.eta * (self.Va.assemble() - self.Vd.assemble() / self.k**2)
        return self.Z

    def solve(self, Einc):
        """Surface current for the incident field Einc, a callable returning
        the (N, 3) complex field at (N, 3) points."""
        if self.Z is None:
            self.assemble()
        self.j = np.linalg.solve(self.Z, -self.Va.load_vector(Einc))
        return self.j

    def far_field(self, dirs, order=6):
        """Far field pattern F (N, 3) in the unit directions dirs (N, 3):
        E_s(r dir) = exp(1i k r) / r F(dir) + O(1/r^2),
        F = -1i k eta / (4 pi) dir x (dir x int_G j exp(-1i k dir.y) ds_y)."""
        X, W = triangle_rule(order)
        y, _, _ = self.Va.geometry(self.Va._all(), X)
        fJ = self.Va.density_times_J(self.j, X) * W[None, :, None]
        Jt = np.exp(-1j * self.k * np.atleast_2d(dirs) @ y.reshape(-1, 3).T) @ fJ.reshape(-1, 3)
        return -1j * self.k * self.eta / (4 * np.pi) * np.cross(dirs, np.cross(dirs, Jt))

    def rcs(self, dirs, E0=1):
        """Bistatic radar cross section 4 pi |F|^2 / |E0|^2 in the directions dirs."""
        return 4 * np.pi * np.sum(np.abs(self.far_field(dirs)) ** 2, axis=-1) / abs(E0) ** 2

    def scattered_field(self, x, order=None):
        """Scattered electric field E_s (N, 3) at points x (N, 3) away from G."""
        A = self.Va.potential(self.j, x, order)
        grad_phi = self.Vd.grad_potential(self.j, x, order)
        return 1j * self.k * self.eta * (A + grad_phi / self.k**2)
