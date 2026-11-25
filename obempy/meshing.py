"""Test surfaces with the gmsh Python API (optional dependency)."""

from pathlib import Path

__all__ = ["sphere_msh", "box_msh"]


def sphere_msh(path, h=1, order=1, radius=1.0):
    """Write a sphere surface mesh (gmsh v2 ASCII) to ``path`` and return it.

    Same as BEM/tests/sphere.geo: characteristic length 0.5/h, geometry
    order ``order`` (1 flat, 2 six-node, 3 ten-node triangles) and the
    physical surface "M:Sphere".
    """
    import gmsh

    path = Path(path)
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("sphere")
        gmsh.model.occ.addSphere(0, 0, 0, radius)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 0.5 / h)
        surf = [t for _, t in gmsh.model.getEntities(2)]
        gmsh.model.setPhysicalName(2, gmsh.model.addPhysicalGroup(2, surf), "M:Sphere")
        gmsh.option.setNumber("Mesh.ElementOrder", order)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def box_msh(path, h=1, order=1, size=(1.0, 1.0, 1.0)):
    """Write the surface of a box (sharp edges and corners) with
    characteristic length 0.5/h and the physical surface "M:Box"."""
    import gmsh

    path = Path(path)
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("box")
        gmsh.model.occ.addBox(0, 0, 0, *size)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 0.5 / h)
        surf = [t for _, t in gmsh.model.getEntities(2)]
        gmsh.model.setPhysicalName(2, gmsh.model.addPhysicalGroup(2, surf), "M:Box")
        gmsh.option.setNumber("Mesh.ElementOrder", order)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path
