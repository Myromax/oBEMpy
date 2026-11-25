"""oBEMpy: Galerkin boundary element methods on closed surfaces in 3D,
a Python port of the MATLAB oBEM package."""

from .boundary_operator import BoundaryOperator
from .double_layer import DoubleLayer
from .efie import EFIE
from .elements import H1Element, HCurlElement, HDivElement
from .geometry import Geometry
from .helmholtz_single_layer import HelmholtzSingleLayer
from .mie import mie_pec_sphere
from .single_layer import SingleLayer

__all__ = ["BoundaryOperator", "DoubleLayer", "EFIE", "Geometry", "H1Element", "HCurlElement",
           "HDivElement", "HelmholtzSingleLayer", "SingleLayer", "mie_pec_sphere"]
__version__ = "0.1.0"
