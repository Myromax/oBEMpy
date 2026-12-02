"""Galerkin boundary integral operators, port of BoundaryOperator.m.

A[i, j] = int_G int_G f_i(x) . k(x, y) f_j(y) ds_y ds_x

on closed triangulated surfaces in 3D with flat or curved triangles
(geometry order 1-3). Subclasses provide the kernel k.

Pairs of elements are integrated depending on how they touch: identical,
common edge, common vertex with Sauter-Schwab transformations, disjoint
with a product of triangle rules (see :func:`obempy.quadrature.simplex_rule`).

Degrees of freedom: node functions 0..Nco-1, then the edge functions of
every edge, then the interior functions of every element.

Array layout (MATLAB -> Python): points are rows, so MATLAB 3 x Nq x nt
arrays are (nt, Nq, 3) here, and an element block A(a,b,p) is A[p, a, b].
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import scipy.sparse as sp

from .lagrange import lagrange_triangle
from .quadrature import simplex_rule, tensor_quad, triangle_rule

__all__ = ["BoundaryOperator"]

# Sauter-Schwab maps for identical triangles:
# (x1, x2, y1, y2) = xi * m_k @ [1, eta1, eta1*eta2, eta1*eta2*eta3]
_SAME = np.array([
    [[1, 0, 0, 0], [1, -1, 1, 0], [1, 0, 0, -1], [1, -1, 0, 0]],
    [[1, 0, 0, -1], [1, -1, 0, 0], [1, 0, 0, 0], [1, -1, 1, 0]],
    [[1, 0, 0, 0], [0, 1, -1, 1], [1, 0, -1, 0], [0, 1, -1, 0]],
    [[1, 0, -1, 0], [0, 1, -1, 0], [1, 0, 0, 0], [0, 1, -1, 1]],
    [[1, 0, 0, -1], [0, 1, 0, -1], [1, 0, 0, 0], [0, 1, -1, 0]],
    [[1, 0, 0, 0], [0, 1, -1, 0], [1, 0, 0, -1], [0, 1, 0, -1]],
], dtype=float)

# points per chunk in pair_integral (pairs * quadrature points)
_CHUNK = 2_000_000


def _bincount(idx, w, n):
    """np.bincount with real or complex weights."""
    if np.iscomplexobj(w):
        return np.bincount(idx, w.real, n) + 1j * np.bincount(idx, w.imag, n)
    return np.bincount(idx, w, n)


class BoundaryOperator(ABC):
    """Base class of the Galerkin boundary operators.

    Parameters
    ----------
    mesh : Geometry of a closed surface (``create_adjacency`` runs if needed)
    fe : element on the reference triangle, e.g. :class:`H1Element`
    field : quantity of the basis in the integrals ('value' for H1)
    """

    #: True if k(x, y) = k(y, x); otherwise both orders are integrated
    symmetric = True
    #: True if the kernel needs the unit outer normals at x and y
    needs_normals = False

    def __init__(self, mesh, fe, field="value"):
        if field not in fe.fields:
            raise ValueError(f"Field '{field}' is not available for {fe.space} elements.")
        self.mesh = mesh
        self.fe = fe
        self.space = fe.space
        self.field = field
        if mesh.ed2el is None:
            mesh.create_adjacency()

        p = max(fe.degree, 1)
        # disjoint: symmetric triangle rules (degree <= 7) are accurate enough
        # for p <= 2; p = 3 needs degree 10 (Duffy rule)
        self.order = {"same": 4 + p, "edge": 4 + p, "vertex": 4 + p,
                      "disjoint": 5 + p if p <= 2 else 2 * p + 4}
        self.create_dofs()
        self.nodes = mesh.co[mesh.elGeo]  # (Nint, nN, 3)

    @abstractmethod
    def kernel(self, d, nx, ny):
        """Kernel values ``(G1, G2)``, G1 = k(x, y) and G2 = k(y, x), each
        (np, Nq), for d = x - y (np, Nq, 3) and the unit outer normals nx, ny
        (np, Nq, 3, or None unless ``needs_normals``)."""

    # ----------------------------------------------------------------- DOFs
    def create_dofs(self):
        """Local to global DOF map ``dofs`` (Nint, DOFsPerElement) and ``Ndof``."""
        m, fe = self.mesh, self.fe
        nV, nE = fe.nodeDOFs, fe.edgeDOFs
        nI = fe.DOFsPerElement - 3 * nV - 3 * nE
        cols = []
        if nV > 0:
            cols.append(m.el)
        for i in range(nE):
            cols.append(nV * m.Nco + m.el2ed * nE + i)
        if nI > 0:
            cols.append(nV * m.Nco + m.Ned * nE + np.arange(m.Nint)[:, None] * nI + np.arange(nI))
        self.dofs = np.hstack(cols).astype(np.int64)
        self.Ndof = nV * m.Nco + m.Ned * nE + m.Nint * nI

    # ------------------------------------------------------------- assembly
    def assemble_matrix(self):
        """Dense Ndof x Ndof matrix from all four pair types."""
        A = np.zeros(self.Ndof * self.Ndof, dtype=complex if self._complex() else float)
        B, Ei, Ej = self.same_element()
        self._add_blocks(A, B, Ei, Ej)
        # each unordered pair appears once: add (i, j) and (j, i)
        for f in (self.same_edge, self.same_vertex, self.disjoint):
            B, Ei, Ej, Bt = f()
            self._add_blocks(A, B, Ei, Ej)
            self._add_blocks(A, Bt.transpose(0, 2, 1), Ej, Ei)
        return A.reshape(self.Ndof, self.Ndof)

    def _complex(self):
        d = np.ones((1, 1, 3))
        n = d if self.needs_normals else None
        return np.iscomplexobj(self.kernel(d, n, n)[0])

    def same_element(self, order=None):
        """Blocks for identical pairs i = j (6 Sauter-Schwab maps)."""
        order = order or self.order["same"]
        t = np.arange(self.mesh.Nint)
        R = self.mesh.el
        w, l = tensor_quad(4, order)
        xi, e1, e2, e3 = l.T
        s = xi[:, None] * np.column_stack([np.ones_like(xi), e1, e1 * e2, e1 * e2 * e3])
        P = np.vstack([s @ m.T for m in _SAME])
        W = np.tile(w * xi**3 * e1**2 * e2, 6)
        A, _ = self.pair_integral(t, t, R, R, P, W, two_way=False)
        return A, self.dofs, self.dofs

    def same_edge(self, order=None):
        """Blocks for pairs sharing one edge (5 Sauter-Schwab maps) and the
        blocks with k(y, x), see :meth:`pair_integral`."""
        order = order or self.order["edge"]
        pairs = self.mesh.ed2el
        Ri = self.mesh.el[pairs[:, 0]]
        Rj = self.mesh.el[pairs[:, 1]]
        shared = (Ri[:, :, None] == Rj[:, None, :]).any(axis=2)
        if not np.all(shared.sum(axis=1) == 2):
            raise ValueError("Every pair in ed2el must share exactly two nodes.")
        # reorder: Ri = [p q r], Rj = [p q s] with (p, q) the shared edge
        perm = np.argsort(~shared, axis=1, kind="stable")
        Ri = np.take_along_axis(Ri, perm, axis=1)
        Rj = np.column_stack([Ri[:, :2], Rj.sum(axis=1) - Ri[:, 0] - Ri[:, 1]])

        w, l = tensor_quad(4, order)
        xi, e1, e2, e3 = l.T
        # (x1, x2, y1, y2), shared edge x2 = y2 = 0
        P = np.vstack([
            np.column_stack([xi, xi * e1 * e3, xi * (1 - e1 * e2), xi * e1 * (1 - e2)]),
            np.column_stack([xi, xi * e1, xi * (1 - e1 * e2 * e3), xi * e1 * e2 * (1 - e3)]),
            np.column_stack([xi * (1 - e1 * e2), xi * e1 * (1 - e2), xi, xi * e1 * e2 * e3]),
            np.column_stack([xi * (1 - e1 * e2 * e3), xi * e1 * e2 * (1 - e3), xi, xi * e1]),
            np.column_stack([xi * (1 - e1 * e2 * e3), xi * e1 * (1 - e2 * e3), xi, xi * e1 * e2]),
        ])
        W = np.concatenate([w * xi**3 * e1**2, np.tile(w * xi**3 * e1**2 * e2, 4)])
        A, At = self.pair_integral(pairs[:, 0], pairs[:, 1], Ri, Rj, P, W)
        return A, self.dofs[pairs[:, 0]], self.dofs[pairs[:, 1]], At

    def same_vertex(self, order=None):
        """Blocks for pairs sharing one node (2 Sauter-Schwab maps)."""
        order = order or self.order["vertex"]
        pairs = self.mesh.node2el
        Ri = self.mesh.el[pairs[:, 0]]
        Rj = self.mesh.el[pairs[:, 1]]
        shared = (Ri[:, :, None] == Rj[:, None, :]).any(axis=2)
        if not np.all(shared.sum(axis=1) == 1):
            raise ValueError("Every pair in node2el must share exactly one node.")
        # reorder: shared node first in both
        ki = np.argmax(shared, axis=1)
        s = Ri[np.arange(len(Ri)), ki]
        kj = np.argmax(Rj == s[:, None], axis=1)
        Ri = self._rotate_first(Ri, ki)
        Rj = self._rotate_first(Rj, kj)

        w, l = tensor_quad(4, order)
        xi, e1, e2, e3 = l.T
        # (x1, x2, y1, y2), shared vertex x = y = (0, 0)
        P = np.vstack([
            np.column_stack([xi, xi * e1, xi * e2, xi * e2 * e3]),
            np.column_stack([xi * e2, xi * e2 * e3, xi, xi * e1]),
        ])
        W = np.tile(w * xi**3 * e2, 2)
        A, At = self.pair_integral(pairs[:, 0], pairs[:, 1], Ri, Rj, P, W)
        return A, self.dofs[pairs[:, 0]], self.dofs[pairs[:, 1]], At

    def disjoint(self, order=None):
        """Blocks for pairs without common nodes: product of a triangle rule
        exact up to degree ``order`` on each triangle."""
        order = order or self.order["disjoint"]
        pairs = self.mesh.disj
        X, w = simplex_rule(order)
        a, b = (g.ravel(order="F") for g in np.meshgrid(np.arange(w.size), np.arange(w.size), indexing="ij"))
        # points on T = {0 <= x2 <= x1 <= 1}: x1 = u + v, x2 = v
        P = np.column_stack([X[a].sum(axis=1), X[a, 1], X[b].sum(axis=1), X[b, 1]])
        W = w[a] * w[b]
        el = self.mesh.el
        A, At = self.pair_integral(pairs[:, 0], pairs[:, 1], el[pairs[:, 0]], el[pairs[:, 1]], P, W)
        return A, self.dofs[pairs[:, 0]], self.dofs[pairs[:, 1]], At

    def pair_integral(self, ti, tj, Ri, Rj, P, W, two_way=True):
        """Integrate the kernel over pairs of triangles.

        A[p, a, b]  = int_Ti int_Tj f_a(x) . k(x, y) f_b(y) ds_y ds_x
        At[p, a, b] = the same with k(y, x) (= A for symmetric kernels);
                      At[p].T is the block of the pair (tj, ti)

        ti, tj : element ids of the pairs
        Ri, Rj : their nodes, reordered as the transformation needs
        P      : (Nq, 4) points (x1, x2, y1, y2) on T = {0 <= x2 <= x1 <= 1};
                 node k of Ri/Rj sits at vertex k of T
        W      : (Nq,) weights

        The points are mapped back to the original node order ``mesh.el``,
        where basis, geometry and Piola frames are evaluated, so A refers to
        dofs[ti] and dofs[tj]. The back mapping permutes barycentric
        coordinates and keeps the area, so W stays valid.
        """
        # map T to the reference triangle: u = x1 - x2, v = x2
        X = np.column_stack([P[:, 0] - P[:, 1], P[:, 1]])
        Y = np.column_stack([P[:, 2] - P[:, 3], P[:, 3]])
        Nq = W.size
        nb = self.fe.DOFsPerElement
        two_way = two_way and not self.symmetric
        dtype = complex if self._complex() else float

        el = self.mesh.el
        pi = self._perm_of(el[ti], Ri)
        pj = self._perm_of(el[tj], Rj)
        key = (pi @ [9, 3, 1]) * 27 + pj @ [9, 3, 1]
        A = np.zeros((len(ti), nb, nb), dtype=dtype)
        At = np.zeros_like(A) if two_way else None
        chunk = max(1, _CHUNK // Nq)

        for k in np.unique(key):
            idx = np.flatnonzero(key == k)
            Xo = self._to_original(X, pi[idx[0]])
            Yo = self._to_original(Y, pj[idx[0]])
            Bx = self.ref_basis(Xo)  # (Nq, nb, nc)
            By = self.ref_basis(Yo)
            nc = Bx.shape[2]
            # K[(q, c, d), (a, b)] = fa_c(X_q) fb_d(Y_q)
            K = np.einsum("qac,qbd->qcdab", Bx, By).reshape(Nq * nc * nc, nb * nb)
            # frames, points and normals once per element of the group
            ui, ii = np.unique(ti[idx], return_inverse=True)
            uj, jj = np.unique(tj[idx], return_inverse=True)
            Fe, _, xe, ne = self.frame(ui, Xo)
            Ff, _, yf, nf = self.frame(uj, Yo)
            scalar = Fe.shape[2] == 1 and nc == 1
            for s in range(0, idx.size, chunk):
                c = idx[s : s + chunk]
                a, b = ii[s : s + chunk], jj[s : s + chunk]
                if self.needs_normals:
                    G1, G2 = self.kernel(xe[a] - yf[b], ne[a], nf[b])
                else:
                    G1, G2 = self.kernel(xe[a] - yf[b], None, None)
                if scalar:
                    M = Fe[a] * Ff[b]
                else:
                    M = np.matmul(Fe[a].swapaxes(2, 3), Ff[b])  # Fx(:,c).Fy(:,d)
                # A[p] = sum_qcd W G M[p, q, c, d] K[(q, c, d), :]
                A[c] += (((W * G1)[:, :, None, None] * M).reshape(c.size, -1) @ K).reshape(-1, nb, nb)
                if two_way:
                    At[c] += (((W * G2)[:, :, None, None] * M).reshape(c.size, -1) @ K).reshape(-1, nb, nb)
        return A, (At if two_way else A)

    # ------------------------------------------------------------- geometry
    def _frame(self, o, C, N, dN):
        """Frames F (nt, Nq, m, nc) with f*J = F f_ref, surface element
        J (nt, Nq), points x and unit outer normals n (nt, Nq, 3) for the
        elements with orientation o (nt,) and geometry nodes C (nt, nN, 3) at
        points with Lagrange values N (Nq, nN) and derivatives dN (Nq, nN, 2).

        With Dk = [x_u, x_v] (3 x 2), J = |x_u x x_v| and o = elOrient:

        H1 value             m = 1, nc = 1: F = J
        HDiv value           m = 3, nc = 2: F = o Dk  (contravariant Piola,
                             phi = o/J Dk phi_ref, normal traces continuous)
        HCurl value          m = 3, nc = 2: F = J Dk inv(Dk^T Dk)  (covariant
                             Piola, tangential traces continuous)
        HDiv div, HCurl curl m = 1, nc = 1: F = o  (o/J div phi_ref and
                             n . curl phi = o/J curl phi_ref)
        """
        x = np.matmul(N, C)
        xu = np.matmul(dN[:, :, 0], C)
        xv = np.matmul(dN[:, :, 1], C)
        cr = np.cross(xu, xv)
        J = np.sqrt(np.sum(cr * cr, axis=2))
        n = cr * (o[:, None] / J)[:, :, None]
        kind = (self.space, self.field)
        if kind == ("H1", "value"):
            F = J[:, :, None, None]
        elif kind == ("HDiv", "value"):
            F = np.stack([xu, xv], axis=3) * o[:, None, None, None]
        elif kind == ("HCurl", "value"):
            # J Dk inv(G) = Dk adj(G) / J with the metric G = Dk^T Dk
            G11 = np.sum(xu * xu, axis=2, keepdims=True)
            G12 = np.sum(xu * xv, axis=2, keepdims=True)
            G22 = np.sum(xv * xv, axis=2, keepdims=True)
            Jk = J[:, :, None]
            F = np.stack([(xu * G22 - xv * G12) / Jk, (xv * G11 - xu * G12) / Jk], axis=3)
        else:  # div, curl
            F = np.broadcast_to(o[:, None, None, None], (o.size, N.shape[0], 1, 1))
        return F, J, x, n

    def frame(self, t, X):
        """Frames, surface element, points and normals of the elements t at
        the reference points X (Nq, 2), see :meth:`_frame`."""
        return self._frame(self.mesh.elOrient[t], self.nodes[t], *lagrange_triangle(self.mesh.geoOrder, X))

    def geometry(self, t, X):
        """Points x (nt, Nq, 3), surface element J (nt, Nq) = |x_u x x_v| and
        outer normal times surface element N (nt, Nq, 3) of the elements t
        at the reference points X (Nq, 2), for flat and curved elements."""
        _, J, x, n = self.frame(t, X)
        return x, J, n * J[:, :, None]

    def ref_basis(self, X):
        """Reference quantities of the basis (see ``field``) at the points X
        (Nq, 2): (Nq, DOFsPerElement, nc), nc = 2 for vector fields, 1 for
        H1 functions, divergences and curls."""
        return self.fe.ref_basis(X, self.field)

    def basis(self, X):
        """Reference basis at X: (Nq, DOFsPerElement) for scalar quantities,
        (Nq, DOFsPerElement, 2) for vector fields."""
        B = self.ref_basis(X)
        return B[:, :, 0] if B.shape[2] == 1 else B

    # ------------------------------------------------ load, mass, evaluation
    def _all(self):
        return np.arange(self.mesh.Nint)

    def load_vector(self, g, order=None):
        """b[i] = int_G g(x) . f_i(x) ds_x.

        g is a callable taking (N, 3) points and returning (N,) or (N, m)
        values, or an (Nint,) / (Nint, m) array of constant values per
        element. order: Gauss points per direction of the triangle rule
        (default 4 + p).
        """
        order = order or 4 + max(self.fe.degree, 1)
        X, W = triangle_rule(order)
        F, _, x, _ = self.frame(self._all(), X)
        B = self.ref_basis(X)  # (Nq, nb, nc)
        nt, Nq, m, nc = F.shape
        if callable(g):
            gq = np.asarray(g(x.reshape(-1, 3))).reshape(nt, Nq, m)
        else:
            gq = np.broadcast_to(np.asarray(g).reshape(nt, 1, m), (nt, Nq, m))
        gF = np.einsum("tqm,tqmc->tqc", gq, F)
        b = np.einsum("q,tqc,qac->ta", W, gF, B)
        return _bincount(self.dofs.ravel(), b.ravel(), self.Ndof)

    def mass(self, order=None):
        """Sparse Gram matrix M[i, j] = int_G f_i . f_j ds."""
        order = order or 4 + max(self.fe.degree, 1)
        X, W = triangle_rule(order)
        F, J, _, _ = self.frame(self._all(), X)
        B = self.ref_basis(X)
        G = np.einsum("tqmc,tqmd->tqcd", F, F) / J[:, :, None, None]
        Me = np.einsum("q,tqcd,qac,qbd->tab", W, G, B, B)
        nb = self.fe.DOFsPerElement
        I = np.repeat(self.dofs, nb, axis=1)
        Jd = np.tile(self.dofs, (1, nb))
        return sp.csr_matrix((Me.ravel(), (I.ravel(), Jd.ravel())), shape=(self.Ndof, self.Ndof))

    def density_times_J(self, sigma, X):
        """Quantity f of the discrete function sigma (Ndof,) times the surface
        element at the reference points X (Nq, 2): (Nint, Nq, m)."""
        F, _, _, _ = self.frame(self._all(), X)
        B = self.ref_basis(X)
        s = np.asarray(sigma)[self.dofs]  # (Nint, nb)
        return np.einsum("tqmc,ta,qac->tqm", F, s, B)

    def evaluate(self, sigma, X):
        """Quantity f of sigma at the reference points X of every element:
        (Nint, Nq), or (Nint, Nq, 3) for vector fields."""
        _, J, _, _ = self.frame(self._all(), X)
        f = self.density_times_J(sigma, X) / J[:, :, None]
        return f[:, :, 0] if f.shape[2] == 1 else f

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _add_blocks(A, B, Ei, Ej):
        """Scatter-add the blocks B[p] at rows Ei[p], columns Ej[p] into the
        flat Ndof*Ndof array A."""
        n = int(round(np.sqrt(A.size)))
        idx = (Ei[:, :, None] * n + Ej[:, None, :]).ravel()
        A += _bincount(idx, B.ravel(), A.size)

    @staticmethod
    def _rotate_first(E, k):
        """Cyclically rotate each row so that column k becomes column 0."""
        idx = (k[:, None] + np.arange(3)) % 3
        return np.take_along_axis(E, idx, axis=1)

    @staticmethod
    def _perm_of(E, R):
        """perm[p] such that R[p] = E[p, perm[p]]."""
        return np.argmax(E[:, None, :] == R[:, :, None], axis=2)

    @staticmethod
    def _to_original(X, perm):
        """Reference points X given for the reordered nodes E[perm] mapped to
        the original node order E: lambda[perm] = lambda'."""
        lam = np.zeros((X.shape[0], 3))
        lam[:, perm] = np.column_stack([1 - X[:, 0] - X[:, 1], X[:, 0], X[:, 1]])
        return lam[:, 1:]
