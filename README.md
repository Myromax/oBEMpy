# oBEMpy

Python port of the MATLAB oBEM package (`../BEM/source/+oBEM`): Galerkin
boundary element methods on closed triangulated surfaces in 3D with flat or
curved triangles (gmsh geometry order 1-3).

Ported so far:

| Python | MATLAB |
|---|---|
| `Geometry` (`load_surface_msh`, `create_adjacency`, `orient`, `part_elements`) | `Geometry.m` (surface part) |
| `H1Element(p)`, any p >= 1 | `elements/H1Element.m` (2D) |
| `HCurlElement(p)`, `HDivElement(p)`, any p >= 0 | `elements/HCurlElement.m`, `HDivElement.m` (2D) |
| `BoundaryOperator` (Sauter-Schwab quadrature, Piola frames, `load_vector`, `mass`, `evaluate`) | `BoundaryOperator.m` |
| `SingleLayer`, `DoubleLayer`, `HelmholtzSingleLayer` (incl. potentials) | `SingleLayer.m`, `DoubleLayer.m`, `HelmholtzSingleLayer.m` |
| `EFIE` (solve, far field, RCS, scattered field) | `EFIE.m` |
| `mie_pec_sphere` | `tools/miePECSphere.m` |
| `quadrature`, `lagrange`, `legendre` | `tools/gaussSimplex.m`, `tensorQuad.m`, `lagrangeTriangle.m`, `LegPoly.m` |

Operator matrices, load vectors and mass matrices agree with the MATLAB
code to machine precision (H1 p = 1..3, H(curl)/H(div) p = 0..2 with all
fields, geometry order 1..3, Laplace and Helmholtz kernels), as do the EFIE
current, far field and scattered field. Assembly times are about the same
as in MATLAB.

Differences to MATLAB: indices are 0-based, coordinates are `(N, 3)` rows,
element blocks are `A[pair, a, b]`, and `parts` is a dict name -> elements.
The basis is built with sympy on construction instead of being loaded from
precomputed `.mat` files; the H1 interior functions use the triangular
index range, so p >= 4 gives an independent basis.

```python
import numpy as np
from obempy import Geometry, H1Element, SingleLayer
from obempy.meshing import sphere_msh

mesh = Geometry().load_surface_msh(sphere_msh("sphere.msh", h=2))
mesh.create_adjacency()
sl = SingleLayer(mesh, H1Element(1))
sigma = np.linalg.solve(sl.assemble(), sl.load_vector(lambda x: x[:, 2]))
u = sl.potential(sigma, np.array([[0.0, 0.0, 0.5]]))
```

Setup and tests:

```
python -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest
.venv/bin/python examples/sphere_convergence.py 1 2 3
.venv/bin/python examples/efie_sphere.py
```

`meshing.sphere_msh` needs the gmsh Python package. In the Flatpak VS Code
sandbox its `libgmsh` needs `libGLU.so.1` next to it in `.venv/lib`.
