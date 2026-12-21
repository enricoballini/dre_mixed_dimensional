# Subset of PorePy 1.6.0 (https://github.com/pmgbergen/porepy), modified in 2026, GPL-3.0 (see LICENSE)
__version__ = "1.6.0"

from porepy.utils.common_constants import *
from porepy.utils.porepy_types import *

from porepy.numerics.linalg import matrix_operations

from porepy.geometry import (
    intersections,
    distances,
    constrain_geometry,
    map_geometry,
    geometry_property_checks,
    half_space,
    domain,
)
from porepy.geometry.domain import Domain

from porepy.params.bc import BoundaryCondition
from porepy.params.tensor import SecondOrderTensor, FourthOrderTensor
from porepy.params.data import Parameters, initialize_data

from porepy.grids.grid import Grid
from porepy.grids.mortar_grid import MortarGrid
from porepy.grids.md_grid import MixedDimensionalGrid
from porepy.grids.mdg_generation import create_mdg
from porepy.grids.structured import CartGrid, TensorGrid
from porepy.grids.simplex import TriangleGrid, TetrahedralGrid
from porepy.grids.point_grid import PointGrid
from porepy.grids.boundary_grid import BoundaryGrid
from porepy.grids import match_grids
from porepy.utils import grid_utils
from porepy.utils.tangential_normal_projection import (
    TangentialNormalProjection,
    set_local_coordinate_projections,
)

from porepy.fracs.line_fracture import LineFracture
from porepy.fracs.fracture_network_2d import FractureNetwork2d
from porepy.fracs.fracture_network import create_fracture_network
from porepy.fracs import meshing

from porepy.numerics.interface_laws.elliptic_discretization import EllipticDiscretization

from porepy.numerics.fv import fvutils
from porepy.numerics.fv.fv_elliptic import FVElliptic
from porepy.numerics.fv.tpfa import Tpfa
from porepy.numerics.fv.mpfa import Mpfa

import porepy.numerics

from porepy.numerics.fv.upwind import Upwind
from porepy.numerics.interface_laws.hyperbolic_interface_laws import UpwindCoupling

from porepy.numerics.nonlinear.nonlinear_solvers import NewtonSolver

from porepy.numerics import ad
from porepy.numerics.ad.operators import wrap_as_ad_array
from porepy.numerics.ad.equation_system import EquationSystem

from porepy.numerics.time_step_control import TimeManager

from porepy import models
from porepy.models.abstract_equations import BalanceEquation, VariableMixin
from porepy.models.geometry import ModelGeometry
from porepy.models.units import Units
from porepy.models.material_constants import FluidConstants, SolidConstants, MaterialConstants
from porepy.models.solution_strategy import SolutionStrategy
from porepy.models import constitutive_laws

from porepy.composite.phase import *
from porepy.composite.mixture import *

from porepy.numerics.fv.hybrid_weighted_average import *
from porepy.numerics.fv.hybrid_upwind import *

from porepy.tobedefined.mobility import *
from porepy.tobedefined.relative_permeability import *
