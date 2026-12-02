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
| `meshing`: `sphere_msh`, `torus_msh`, `capacitor_msh`, `box_msh` (gmsh API) | `tests/sphere.geo`, `torus.geo`, `examples/capacitor3d.geo` |

Not ported on purpose: the volume-FEM parts of the MATLAB element classes
(stiffness/mass assembly, 3D bases, `matrixarray`, `refTensorMatrices`,
`geometryFactor`); they are not used by the boundary operators and live in
oFEMpy.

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

Examples (matplotlib for the plots; `--out DIR` saves PNGs, `--no-plot`
only prints):

| Python | MATLAB |
|---|---|
| `examples/capacitor_3d.py` | `examples/CapacitorExample3d.m` |
| `examples/efie_scattering_sphere.py` | `examples/EFIEScatteringSphere.m` |
| `examples/sphere_convergence.py` | `tests/sphereConvergence.m` |
| `examples/laplace_studies.py order\|curved\|torus` | `tests/sphereOrder.m`, `sphereCurved.m`, `torusTest.m` |
| `examples/efie_sphere.py` | `tests/efieTest.m` |

Setup and tests:

```
python -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest              # fast tests (~1.5 min)
.venv/bin/python -m pytest -m examples  # run the example scripts (~3 min)
.venv/bin/python examples/sphere_convergence.py 1 2 3
.venv/bin/python examples/efie_sphere.py
```

`meshing.sphere_msh` needs the gmsh Python package. In the Flatpak VS Code
sandbox its `libgmsh` needs `libGLU.so.1` next to it in `.venv/lib`.
