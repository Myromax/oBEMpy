"""Test and example surfaces with the gmsh Python API (optional dependency).

Each function writes a gmsh v2 ASCII surface mesh to ``path`` and returns
the path. ``h`` is the refinement level and ``order`` the geometry order
(1 flat, 2 six-node, 3 ten-node triangles), as the ``-setnumber h`` and
``-setnumber o`` arguments of the .geo files in BEM/tests and BEM/examples.
"""

from pathlib import Path

__all__ = ["sphere_msh", "box_msh", "torus_msh", "capacitor_msh"]


def _write(path, name, build, order, options=()):
    """Run ``build(gmsh)`` (geometry, sizes, physical groups) and write the
    2D mesh of geometry order ``order`` to ``path``."""
    import gmsh

    path = Path(path)
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(name)
        build(gmsh)
        for key, value in options:
            gmsh.option.setNumber(key, value)
        gmsh.option.setNumber("Mesh.ElementOrder", order)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def _physical(gmsh, surfaces, name):
    gmsh.model.setPhysicalName(2, gmsh.model.addPhysicalGroup(2, surfaces), name)


def sphere_msh(path, h=1, order=1, radius=1.0):
    """Sphere (BEM/tests/sphere.geo): characteristic length 0.5/h at the
    points, physical surface "M:Sphere"."""

    def build(gmsh):
        gmsh.model.occ.addSphere(0, 0, 0, radius)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 0.5 / h)
        _physical(gmsh, [t for _, t in gmsh.model.getEntities(2)], "M:Sphere")

    return _write(path, "sphere", build, order)


def box_msh(path, h=1, order=1, size=(1.0, 1.0, 1.0)):
    """Surface of a box (sharp edges and corners), characteristic length
    0.5/h, physical surface "M:Box"."""

    def build(gmsh):
        gmsh.model.occ.addBox(0, 0, 0, *size)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 0.5 / h)
        _physical(gmsh, [t for _, t in gmsh.model.getEntities(2)], "M:Box")

    return _write(path, "box", build, order)


def torus_msh(path, h=1, order=1, R=1.0, r=0.4):
    """Torus (BEM/tests/torus.geo) with major radius R and minor radius r:
    maximum mesh size 0.5/h, physical surface "M:Torus"."""

    def build(gmsh):
        gmsh.model.occ.addTorus(0, 0, 0, R, r)
        gmsh.model.occ.synchronize()
        _physical(gmsh, [t for _, t in gmsh.model.getEntities(2)], "M:Torus")

    return _write(path, "torus", build, order,
                  [("Mesh.MeshSizeMax", 0.5 / h), ("Mesh.MeshSizeFromCurvature", 0)])


def capacitor_msh(path, h=1, order=1):
    """Plate capacitor (BEM/examples/capacitor3d.geo): two conducting plates
    0.001 x 0.01 x 0.01 at x = [-0.001, 0] and [0.02, 0.021], maximum mesh
    size 0.001/h, physical surfaces "M:LeftPlate" and "M:RightPlate"."""
    width, height, depth, t = 0.02, 0.01, 0.01, 0.001

    def build(gmsh):
        left = gmsh.model.occ.addBox(-t, 0, 0, t, height, depth)
        right = gmsh.model.occ.addBox(width, 0, 0, t, height, depth)
        gmsh.model.occ.synchronize()
        for vol, name in ((left, "M:LeftPlate"), (right, "M:RightPlate")):
            faces = gmsh.model.getBoundary([(3, vol)], oriented=False)
            _physical(gmsh, [s for _, s in faces], name)

    return _write(path, "capacitor", build, order, [("Mesh.MeshSizeMax", height / (10 * h))])
