"""H(div) element on the reference triangle, port of the 2D part of
elements/HDivElement.m: the H(curl) basis rotated by -90 degrees,
(n1, n2) -> (n2, -n1), so the normal traces are the H(curl) tangential
traces and the divergence is the H(curl) curl."""

from __future__ import annotations

from .hcurl import HCurlElement

__all__ = ["HDivElement"]


class HDivElement:
    """H(div) conforming element of degree ``degree`` >= 0 on the triangle.

    p = 0: Raviart-Thomas (RWG), one DOF per edge; p >= 1: full P_p^2
    (Brezzi-Douglas-Marini). Fields: 'value' (contravariant Piola
    transform) and 'div' (surface divergence).
    """

    space = "HDiv"
    fields = ("value", "div")

    def __init__(self, degree: int = 0):
        self._hc = HCurlElement(degree)
        self.degree = degree
        self.nodeDOFs = 0
        self.edgeDOFs = self._hc.edgeDOFs
        self.interiorDOFs = self._hc.interiorDOFs
        self.DOFsPerElement = self._hc.DOFsPerElement

    def N(self, X):
        """Reference basis at the points X (Nq, 2): (Nq, DOFsPerElement, 2)."""
        Nc = self._hc.N(X)
        return Nc[:, :, ::-1] * [1, -1]

    def divN(self, X):
        """Reference divergence at X: (Nq, DOFsPerElement)."""
        return self._hc.curlN(X)

    def ref_basis(self, X, field="value"):
        """(Nq, DOFsPerElement, nc): nc = 2 for 'value', 1 for 'div'."""
        if field == "value":
            return self.N(X)
        if field == "div":
            return self.divN(X)[:, :, None]
        raise ValueError(f"Field '{field}' is not available for HDiv elements.")
