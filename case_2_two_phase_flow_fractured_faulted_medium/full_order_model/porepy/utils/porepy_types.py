from typing import Union

import porepy as pp

all = ["number", "GridLike", "discretization_type"]
GridLike = Union["pp.Grid", "pp.MortarGrid"]

number = Union[float, int]

discretization_type = Union[
    "pp.numerics.discretization.Discretization",
    "pp.numerics.interface_laws.abstract_interface_law.AbstractInterfaceLaw",
]
