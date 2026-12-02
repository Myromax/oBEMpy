import pytest

from obempy import Geometry
from obempy.meshing import box_msh, capacitor_msh, sphere_msh, torus_msh


def _cached(tmp_path_factory, make, name):
    cache = {}
    d = tmp_path_factory.mktemp(name)

    def get(h=1, order=1):
        if (h, order) not in cache:
            m = Geometry().load_surface_msh(make(d / f"{name}_h{h}_o{order}.msh", h=h, order=order))
            m.create_adjacency()
            cache[h, order] = m
        return cache[h, order]

    return get


@pytest.fixture(scope="session")
def sphere(tmp_path_factory):
    """sphere(h, order) -> unit sphere Geometry with create_adjacency done (cached)."""
    return _cached(tmp_path_factory, sphere_msh, "sphere")


@pytest.fixture(scope="session")
def box(tmp_path_factory):
    """box(h, order) -> unit cube surface (sharp edges), cached."""
    return _cached(tmp_path_factory, box_msh, "box")


@pytest.fixture(scope="session")
def torus(tmp_path_factory):
    """torus(h, order) -> torus (R = 1, r = 0.4), cached."""
    return _cached(tmp_path_factory, torus_msh, "torus")


@pytest.fixture(scope="session")
def capacitor(tmp_path_factory):
    """capacitor(h) -> the two plates of the capacitor example, cached."""
    return _cached(tmp_path_factory, capacitor_msh, "capacitor")
