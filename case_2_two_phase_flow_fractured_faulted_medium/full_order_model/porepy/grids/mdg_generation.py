from __future__ import annotations

import inspect
from typing import Callable, Literal, Optional

import numpy as np

import porepy as pp
from porepy.fracs.fracture_network_2d import FractureNetwork2d



FractureNetwork = FractureNetwork2d


def _validate_args_types(
    grid_type: Literal["simplex", "cartesian", "tensor_grid"],
    meshing_args: dict,
    fracture_network: FractureNetwork,
):

    if not isinstance(grid_type, str):
        raise TypeError("grid_type must be str, not %r" % type(grid_type))

    if not isinstance(meshing_args, dict):
        raise TypeError("meshing_args must be dict, not %r" % type(meshing_args))

    valid_fracture_network: bool = isinstance(fracture_network, FractureNetwork2d)
    if not valid_fracture_network:
        raise TypeError(
            "fracture_network must be FractureNetwork2d or FractureNetwork3d, not %r"
            % type(fracture_network)
        )


def _validate_grid_type_value(
    grid_type: Literal["simplex", "cartesian", "tensor_grid"]
):
    valid_type: bool = grid_type in ["simplex", "cartesian", "tensor_grid"]
    if not valid_type:
        raise ValueError(
            "grid_type must be in ['simplex', 'cartesian', 'tensor_grid'] not %r"
            % grid_type
        )


def _validate_simplex_meshing_args_values(meshing_args: dict):
    cell_size: Optional[float] = meshing_args.get("cell_size", None)
    cell_size_min: Optional[float] = meshing_args.get("cell_size_min", cell_size)
    cell_size_boundary: Optional[float] = meshing_args.get(
        "cell_size_boundary", cell_size
    )
    cell_size_fracture: Optional[float] = meshing_args.get(
        "cell_size_fracture", cell_size
    )

    cell_size_q: bool = cell_size is not None
    if cell_size_q:
        if not isinstance(cell_size, float):
            raise TypeError("cell_size must be float, not %r" % type(cell_size))
        if not cell_size > 0:
            raise ValueError("cell_size must be strictly positive %r" % cell_size)

    cell_size_min_q: bool = cell_size_min is not None
    if cell_size_min_q:
        if not isinstance(cell_size_min, float):
            raise TypeError("cell_size_min must be float, not %r" % type(cell_size_min))
        if not cell_size_min > 0:
            raise ValueError(
                "cell_size_min must be strictly positive %r" % cell_size_min
            )
    else:
        raise ValueError("cell_size or cell_size_min must be provided.")

    cell_size_boundary_q: bool = cell_size_boundary is not None
    if cell_size_boundary_q:
        if not isinstance(cell_size_boundary, float):
            raise TypeError(
                "cell_size_boundary must be float, not %r" % type(cell_size_boundary)
            )
        if not cell_size_boundary > 0:
            raise ValueError(
                "cell_size_boundary must be strictly positive %r" % cell_size_boundary
            )
    else:
        raise ValueError("cell_size or cell_size_boundary must be provided.")

    cell_size_fracture_q: bool = cell_size_fracture is not None
    if cell_size_fracture_q:
        if not isinstance(cell_size_fracture, float):
            raise TypeError(
                "cell_size_fracture must be float, not %r" % type(cell_size_fracture)
            )
        if not cell_size_fracture > 0:
            raise ValueError(
                "cell_size_fracture must be strictly positive %r" % cell_size_fracture
            )
    else:
        raise ValueError("cell_size or cell_size_fracture must be provided.")


def _validate_cartesian_meshing_args_values(dimension: int, meshing_args: dict):
    cell_size: Optional[float] = meshing_args.get("cell_size", None)
    cell_size_x: Optional[float] = meshing_args.get("cell_size_x", cell_size)
    cell_size_y: Optional[float] = meshing_args.get("cell_size_y", cell_size)
    cell_size_z: Optional[float] = meshing_args.get("cell_size_z", cell_size)

    cell_size_q: bool = cell_size is not None
    if cell_size_q:
        if not isinstance(cell_size, float):
            raise TypeError("cell_size must be float, not %r" % type(cell_size))
        if not cell_size > 0:
            raise ValueError("cell_size must be strictly positive %r" % cell_size)

    cell_size_x_q: bool = cell_size_x is not None
    if cell_size_x_q:
        if not isinstance(cell_size_x, float):
            raise TypeError("cell_size_x must be float, not %r" % type(cell_size_x))
        if not cell_size_x > 0:
            raise ValueError("cell_size_x must be strictly positive %r" % cell_size_x)
    else:
        raise ValueError("cell_size or cell_size_x must be provided.")

    cell_size_y_q: bool = cell_size_y is not None
    if cell_size_y_q:
        if not isinstance(cell_size_y, float):
            raise TypeError("cell_size_y must be float, not %r" % type(cell_size_y))
        if not cell_size_y > 0:
            raise ValueError("cell_size_y must be strictly positive %r" % cell_size_y)
    else:
        raise ValueError("cell_size or cell_size_y must be provided.")

    cell_size_z_q: bool = cell_size_z is not None
    if cell_size_z_q:
        if not isinstance(cell_size_z, float):
            raise TypeError("cell_size_z must be float, not %r" % type(cell_size_z))
        if not cell_size_z > 0:
            raise ValueError("cell_size_z must be strictly positive %r" % cell_size_z)
    else:
        if dimension == 3:
            raise ValueError("cell_size or cell_size_z must be provided.")


def _validate_tensor_grid_meshing_args_values(domain: pp.Domain, meshing_args: dict):
    cell_size: Optional[float] = meshing_args.get("cell_size", None)
    x_pts: Optional[np.ndarray] = meshing_args.get("x_pts", None)
    y_pts: Optional[np.ndarray] = meshing_args.get("y_pts", None)
    z_pts: Optional[np.ndarray] = meshing_args.get("z_pts", None)

    cell_size_q: bool = cell_size is not None
    if cell_size_q:
        if not isinstance(cell_size, float):
            raise TypeError("cell_size must be float, not %r" % type(cell_size))
        if not cell_size > 0:
            raise ValueError("cell_size must be strictly positive %r" % cell_size)

    x_pts_q: bool = x_pts is not None
    if x_pts_q:
        if not isinstance(x_pts, np.ndarray):
            raise TypeError("x_pts must be np.ndarray, not %r" % type(x_pts))
        x_range = np.array([np.min(x_pts), np.max(x_pts)])
        box_x_range = np.array(
            [domain.bounding_box["xmin"], domain.bounding_box["xmax"]]
        )
        valid_range = np.isclose(x_range, box_x_range)
        if not np.all(valid_range):
            raise ValueError(
                "The points np.min(x_pts), np.max(x_pts) must be on the boundary."
            )

    y_pts_q: bool = y_pts is not None
    if y_pts_q:
        if not isinstance(y_pts, np.ndarray):
            raise TypeError("y_pts must be np.ndarray, not %r" % type(y_pts))
        y_range = np.array([np.min(y_pts), np.max(y_pts)])
        box_y_range = np.array(
            [domain.bounding_box["ymin"], domain.bounding_box["ymax"]]
        )
        valid_range = np.isclose(y_range, box_y_range)
        if not np.all(valid_range):
            raise ValueError(
                "The points np.min(y_pts), np.max(y_pts) must be on the boundary."
            )

    z_pts_q: bool = z_pts is not None and domain.dim == 3
    if z_pts_q:
        if not isinstance(z_pts, np.ndarray):
            raise TypeError("z_pts must be np.ndarray, not %r" % type(z_pts))
        z_range = np.array([np.min(z_pts), np.max(z_pts)])
        box_z_range = np.array(
            [domain.bounding_box["zmin"], domain.bounding_box["zmax"]]
        )
        valid_range = np.isclose(z_range, box_z_range)
        if not np.all(valid_range):
            raise ValueError(
                "The points np.min(z_pts), np.max(z_pts) must be on the boundary."
            )

    if not cell_size_q and not x_pts_q:
        raise ValueError("cell_size or x_pts must be provided.")

    if not cell_size_q and not y_pts_q:
        raise ValueError("cell_size or y_pts must be provided.")

    if domain.dim == 3:
        if not cell_size_q and not z_pts_q:
            raise ValueError("cell_size or z_pts must be provided.")




def _infer_dimension_from_network(fracture_network: FractureNetwork) -> int:
    if isinstance(fracture_network, FractureNetwork2d):
        return 2


def _validate_args(
    grid_type: Literal["simplex", "cartesian", "tensor_grid"],
    meshing_args: dict,
    fracture_network: FractureNetwork,
):

    _validate_args_types(grid_type, meshing_args, fracture_network)
    _validate_grid_type_value(grid_type)

    if fracture_network.domain is None and grid_type != "simplex":
        raise ValueError(
            "fracture_network without a domain is only supported for unstructured simplex"
            " meshes, not for %r" % grid_type
        )

    if grid_type == "simplex":
        _validate_simplex_meshing_args_values(meshing_args)
    elif grid_type == "cartesian":
        dimension = _infer_dimension_from_network(fracture_network)
        _validate_cartesian_meshing_args_values(dimension, meshing_args)
    elif grid_type == "tensor_grid":
        if fracture_network.domain is not None:
            _validate_tensor_grid_meshing_args_values(
                fracture_network.domain, meshing_args
            )


def _preprocess_simplex_args(
    meshing_args: dict, kwargs: dict, mesh_function: Callable
) -> tuple:

    defaults: dict[str, inspect.Parameter] = dict(
        inspect.signature(mesh_function).parameters.items()
    )
    defaults.pop("self")
    defaults.pop("mesh_args")
    defaults.pop("kwargs")

    extra_args_list: list = [
        kwargs.get(key, val.default) for (key, val) in defaults.items()
    ]

    [kwargs.pop(key) for key in defaults if key in kwargs]

    lower_level_args: dict = {}
    cell_size: Optional[float] = meshing_args.get("cell_size", None)
    lower_level_args["mesh_size_min"] = meshing_args.get("cell_size_min", cell_size)
    lower_level_args["mesh_size_bound"] = meshing_args.get(
        "cell_size_boundary", cell_size
    )
    lower_level_args["mesh_size_frac"] = meshing_args.get(
        "cell_size_fracture", cell_size
    )

    return (lower_level_args, extra_args_list, kwargs)






def create_mdg(
    grid_type: Literal["simplex", "cartesian", "tensor_grid"],
    meshing_args: dict,
    fracture_network: FractureNetwork,
    **kwargs,
) -> pp.MixedDimensionalGrid:

    _validate_args(grid_type, meshing_args, fracture_network)

    mdg: pp.MixedDimensionalGrid

    if grid_type == "simplex":
        dim: int = _infer_dimension_from_network(fracture_network)

        if dim == 2:
            (lower_level_args, extra_args, kwargs) = _preprocess_simplex_args(
                meshing_args, kwargs, FractureNetwork2d.mesh
            )

            mdg = fracture_network.mesh(lower_level_args, *extra_args, **kwargs)

    return mdg
