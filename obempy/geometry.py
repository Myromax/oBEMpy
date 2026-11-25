"""Triangulated closed surfaces in 3D, port of the BEM part of Geometry.m."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order, connected_components

from .lagrange import lagrange_nodes, lagrange_triangle
from .quadrature import gauss_simplex

__all__ = ["Geometry"]

# gmsh element types of flat, 6-node and 10-node triangles (geometry order 1, 2, 3)
_TRI_TYPES = {2: 1, 9: 2, 21: 3}


class Geometry:
    """Closed triangulated surface with flat or curved triangles.

    Attributes (all indices 0-based):

    * ``co``       (Nnodes, 3) coordinates; the vertex nodes come first
                   (0..Nco-1), the additional nodes of curved elements follow
    * ``Nco``      number of vertex nodes
    * ``el``       (Nint, 3) vertex nodes of every triangle
    * ``elGeo``    (Nint, nN) all geometry nodes in gmsh order (nN = 3, 6, 10)
    * ``geoOrder`` geometry order 1, 2 or 3
    * ``Nint``     number of triangles
    * ``parts``    dict name -> element indices of the physical surfaces "M:<name>"

    Set by :meth:`create_adjacency`:

    * ``ed`` (Ned, 2), ``el2ed`` (Nint, 3), ``Ned``: edges (ascending nodes)
      and the element to edge map for the local edges 1-2, 1-3, 2-3
    * ``ed2el``   (Ned, 2) pairs of elements sharing an edge
    * ``node2el`` (n, 2) pairs sharing exactly one node
    * ``disj``    (n, 2) pairs without common nodes (all with i < j)
    * ``elOrient`` (Nint,) +1/-1 so that elOrient * (dx/du x dx/dv) is the
      outer normal
    """

    def __init__(self):
        self.co = None
        self.Nco = 0
        self.el = None
        self.elGeo = None
        self.geoOrder = 1
        self.Nint = 0
        self.parts = {}
        self.ed = None
        self.el2ed = None
        self.Ned = 0
        self.ed2el = None
        self.node2el = None
        self.disj = None
        self.elOrient = None

    @classmethod
    def from_arrays(cls, co, el, geo_order=1):
        """Surface from coordinates (Nnodes, 3) and geometry nodes (Nint, nN),
        vertex nodes numbered first."""
        g = cls()
        g.co = np.asarray(co, dtype=float)
        g.elGeo = np.asarray(el, dtype=np.int64)
        g.el = g.elGeo[:, :3].copy()
        g.geoOrder = geo_order
        g.Nco = int(g.el.max()) + 1
        g.Nint = g.el.shape[0]
        return g

    # ------------------------------------------------------------------ io
    def load_surface_msh(self, file_name):
        """Load a surface from a gmsh v2 ASCII .msh file.

        All triangles must be of one type: flat (2) or curved with 6 (9) or
        10 (21) nodes, with exactly two tags. The nodes are renumbered so the
        vertex nodes come first, in ascending order of their gmsh tags.
        Physical surfaces named "M:<name>" become ``parts[name]``.
        """
        path = Path(file_name)
        if path.suffix == "":
            path = path.with_suffix(".msh")
        if not path.exists():
            raise FileNotFoundError(f'msh-file "{path}" not found.')
        lines = path.read_text().splitlines()
        sec = {s.strip(): i for i, s in enumerate(lines) if s.startswith("$")}
        if "$MeshFormat" in sec and not lines[sec["$MeshFormat"] + 1].startswith("2"):
            raise ValueError("Only gmsh msh format 2 is supported (save with -format msh2).")

        j = sec["$Nodes"]
        n = int(lines[j + 1])
        nodes = np.array([s.split() for s in lines[j + 2 : j + 2 + n]], dtype=float)
        tags = nodes[:, 0].astype(np.int64)
        coords = nodes[:, 1:4]

        j = sec["$Elements"]
        n = int(lines[j + 1])
        rows = [s.split() for s in lines[j + 2 : j + 2 + n]]
        types = np.array([int(r[1]) for r in rows])
        present = [t for t in _TRI_TYPES if np.any(types == t)]
        if len(present) != 1:
            raise ValueError("Exactly one triangle type (msh 2, 9 or 21) expected.")
        g = _TRI_TYPES[present[0]]
        tri_rows = [r for r, t in zip(rows, types) if t == present[0]]
        if any(int(r[2]) != 2 for r in tri_rows):
            raise ValueError("Triangles must have exactly two tags.")
        nN = len(lagrange_nodes(g))
        tri = np.array([r[5 : 5 + nN] for r in tri_rows], dtype=np.int64)
        phys = np.array([int(r[3]) for r in tri_rows])

        # renumber: vertex nodes first, then edge/interior nodes
        vert = np.unique(tri[:, :3])
        rest = np.setdiff1d(np.unique(tri), vert)
        order = np.concatenate([vert, rest])
        row = np.full(tags.max() + 1, -1)
        row[tags] = np.arange(tags.size)
        new = np.full(tags.max() + 1, -1)
        new[order] = np.arange(order.size)

        self.__init__()
        self.co = coords[row[order]]
        self.elGeo = new[tri]
        self.el = self.elGeo[:, :3].copy()
        self.geoOrder = g
        self.Nco = vert.size
        self.Nint = tri.shape[0]

        if "$PhysicalNames" in sec:
            j = sec["$PhysicalNames"]
            for s in lines[j + 2 : j + 2 + int(lines[j + 1])]:
                dim, tag, name = s.split(maxsplit=2)
                name = name.strip().strip('"')
                if int(dim) == 2 and name.startswith("M:"):
                    self.parts[name[2:]] = np.flatnonzero(phys == int(tag))
        return self

    def part_elements(self, name):
        """Indices of the elements of the part ``name``."""
        if name not in self.parts:
            raise KeyError(f'Part "{name}" not found.')
        return self.parts[name]

    # ------------------------------------------------------------ topology
    def create_edges(self):
        """Edges (sorted node pairs) and the element to edge map for the
        local edges 1-2, 1-3, 2-3."""
        ed = np.sort(self.el[:, [0, 1, 0, 2, 1, 2]].reshape(-1, 2), axis=1)
        self.ed, ic = np.unique(ed, axis=0, return_inverse=True)
        self.el2ed = ic.reshape(self.Nint, 3)
        self.Ned = self.ed.shape[0]

    def create_adjacency(self):
        """Sort all pairs of elements by the number of shared nodes into
        ``ed2el`` (edge), ``node2el`` (single node) and ``disj`` (none);
        identical pairs are i = j. Sorts the nodes of every element
        ascending first (permuting ``elGeo`` along), so each edge runs from
        the lower to the higher global node in all its elements, which the
        odd edge functions of higher order need. Then calls :meth:`orient`.
        """
        perm = np.argsort(self.el, axis=1, kind="stable")
        self.el = np.take_along_axis(self.el, perm, axis=1)
        self.elGeo = self._permute_geo_nodes(self.elGeo, perm, self.geoOrder)
        self.create_edges()

        # every edge of a closed surface belongs to exactly 2 elements
        cnt = np.bincount(self.el2ed.ravel(), minlength=self.Ned)
        if np.any(cnt != 2):
            raise ValueError("The surface is not closed: every edge needs exactly two elements.")
        idx = np.argsort(self.el2ed.ravel(), kind="stable")
        self.ed2el = np.sort((idx // 3).reshape(-1, 2), axis=1)

        # number of shared nodes of all pairs i < j
        C = sp.csr_matrix(
            (np.ones(3 * self.Nint), (np.repeat(np.arange(self.Nint), 3), self.el.ravel())),
            shape=(self.Nint, self.Nco),
        )
        S = sp.triu(C @ C.T, k=1).tocoo()
        one = S.data == 1
        self.node2el = np.column_stack([S.row[one], S.col[one]])
        touch = np.zeros((self.Nint, self.Nint), dtype=bool)
        touch[S.row, S.col] = True
        touch[np.tril_indices(self.Nint)] = True
        self.disj = np.column_stack(np.nonzero(~touch))
        self.orient()

    def orient(self):
        """Set ``elOrient`` so that elOrient[e] * (dx/du x dx/dv), with the node
        order ``el``, is the outer normal of element e.

        Neighbouring elements must run through their common edge in opposite
        directions; every connected component is then turned so that its
        enclosed volume (1/3) int x.n ds is positive. Components inside other
        components (cavities) are not detected and also get normals pointing
        away from their inside.
        """
        # direction of the local edges 1-2, 1-3, 2-3 in the cycle 1-2-3-1
        dloc = np.array([1, -1, 1])
        e1, e2 = self.ed2el[:, 0], self.ed2el[:, 1]
        edges = np.arange(self.Ned)[:, None]
        k1 = np.argmax(self.el2ed[e1] == edges, axis=1)
        k2 = np.argmax(self.el2ed[e2] == edges, axis=1)
        rel = -dloc[k1] * dloc[k2]  # elOrient[e2] = rel * elOrient[e1]

        R = sp.csr_matrix(
            (np.concatenate([rel, rel]), (np.concatenate([e1, e2]), np.concatenate([e2, e1]))),
            shape=(self.Nint, self.Nint),
        )
        ncomp, comp = connected_components(R, directed=False)
        o = np.zeros(self.Nint)
        for c in range(ncomp):
            seed = np.flatnonzero(comp == c)[0]
            order, pred = breadth_first_order(R, seed, directed=False)
            r = np.asarray(R[pred[order[1:]], order[1:]]).ravel()
            o[seed] = 1
            for t, p, s in zip(order[1:], pred[order[1:]], r):
                o[t] = o[p] * s
        if np.any(o[e1] * o[e2] != rel):
            raise ValueError("The surface is not orientable.")

        # outward: positive enclosed volume per component (rule exact for
        # the polynomial x.(x_u x x_v) of degree 3*geoOrder-2 <= 7)
        W, X = gauss_simplex(7)
        N, dN = lagrange_triangle(self.geoOrder, X)
        C = self.co[self.elGeo]  # (Nint, nN, 3)
        x = np.einsum("qn,tnd->tqd", N, C)
        n = np.cross(np.einsum("qn,tnd->tqd", dN[:, :, 0], C), np.einsum("qn,tnd->tqd", dN[:, :, 1], C))
        vol = o * np.einsum("q,tq->t", W, np.sum(x * n, axis=2)) / 3
        flip = np.bincount(comp, weights=vol) < 0
        o[flip[comp]] *= -1
        self.elOrient = o

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _permute_geo_nodes(E, perm, g):
        """Reorder the geometry nodes E (Nint, nN) after the vertices were
        reordered as new vertex k = old vertex perm[:, k]: new node j is the
        old node at the same point."""
        B = lagrange_nodes(g)
        bary = np.column_stack([1 - B.sum(axis=1), B])
        E = E.copy()
        P, kp = np.unique(perm, axis=0, return_inverse=True)
        for k, p in enumerate(P):
            lam_old = np.zeros_like(bary)
            lam_old[:, p] = bary  # old barycentric coordinates of the new nodes
            idx = np.argmin(np.abs(lam_old[:, None, :] - bary[None, :, :]).sum(axis=2), axis=1)
            sel = kp.ravel() == k
            E[sel] = E[sel][:, idx]
        return E
