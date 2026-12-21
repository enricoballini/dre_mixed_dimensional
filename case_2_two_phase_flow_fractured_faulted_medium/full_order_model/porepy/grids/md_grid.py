from __future__ import annotations

from typing import Any, Iterable, Literal, Optional, Union, overload

import numpy as np
from scipy import sparse as sps

import porepy as pp
from porepy.grids import mortar_grid



class MixedDimensionalGrid:
    def __init__(self) -> None:
        self.name = "Mixed-dimensional grid"

        self._subdomain_data: dict[pp.Grid, dict] = {}

        self._interface_data: dict[pp.MortarGrid, dict] = {}

        self._interface_to_subdomains: dict[pp.MortarGrid, tuple[pp.Grid, pp.Grid]] = {}

        self._subdomain_boundary_grids: dict[pp.Grid, pp.BoundaryGrid] = {}

    def __contains__(self, key: Any) -> bool:
        if isinstance(key, pp.Grid):
            return key in self._subdomain_data
        elif isinstance(key, pp.MortarGrid):
            return key in self._interface_data

        return False

    @overload
    def subdomains(
        self, return_data: Literal[False] = False, dim: Optional[int] = None
    ) -> list[pp.Grid]:
        ...

    @overload
    def subdomains(
        self, return_data: Literal[True], dim: Optional[int] = None
    ) -> list[tuple[pp.Grid, dict]]:
        ...

    def subdomains(
        self, return_data: bool = False, dim: Optional[int] = None
    ) -> Union[list[pp.Grid], list[tuple[pp.Grid, dict]]]:
        subdomains: list[pp.Grid] = list()
        data_list: list[dict] = list()
        for sd, data in self._subdomain_data.items():
            if dim is None or dim == sd.dim:
                subdomains.append(sd)
                data_list.append(data)
        sort_ind = self.argsort_grids(subdomains)


        if return_data:
            return [(subdomains[i], data_list[i]) for i in sort_ind]
        else:
            return [subdomains[i] for i in sort_ind]

    @overload
    def interfaces(
        self,
        return_data: Literal[False] = False,
        dim: Optional[int] = None,
        codim: Optional[int] = None,
    ) -> list[pp.MortarGrid]:
        ...

    @overload
    def interfaces(
        self,
        return_data: Literal[True],
        dim: Optional[int] = None,
        codim: Optional[int] = None,
    ) -> list[tuple[pp.MortarGrid, dict]]:
        ...

    def interfaces(
        self,
        return_data: bool = False,
        dim: Optional[int] = None,
        codim: Optional[int] = None,
    ) -> Union[list[pp.MortarGrid], list[tuple[pp.MortarGrid, dict]]]:
        interfaces: list[pp.MortarGrid] = list()
        data_list: list[dict] = list()
        for intf, data in self._interface_data.items():
            if (dim is None or intf.dim == dim) and (
                codim is None or intf.codim == codim
            ):
                interfaces.append(intf)
                data_list.append(data)


        sort_ind = self.argsort_grids(interfaces)
        if return_data:
            return [(interfaces[i], data_list[i]) for i in sort_ind]
        else:
            return [interfaces[i] for i in sort_ind]

    def boundaries(self, dim: Optional[int] = None) -> list[pp.BoundaryGrid]:
        if self._subdomain_data and not self._subdomain_boundary_grids:
            raise ValueError(
                "There are subdomains in the mixed-dimensional grid, but no boundary "
                "grids. This is probably not intended."
            )
        boundaries: list[pp.BoundaryGrid] = list()
        for bg in self._subdomain_boundary_grids.values():
            if dim is None or dim == bg.dim:
                boundaries.append(bg)
        sort_ind = self.argsort_grids(boundaries)
        return [boundaries[i] for i in sort_ind]


    def interface_to_subdomain_pair(
        self, intf: pp.MortarGrid
    ) -> tuple[pp.Grid, pp.Grid]:
        subdomains: tuple[pp.Grid, pp.Grid] = self._interface_to_subdomains[intf]

        return self.sort_subdomain_tuple(subdomains)


    def subdomain_to_interfaces(self, sd: pp.Grid) -> list[pp.MortarGrid]:
        interfaces: list[pp.MortarGrid] = list()
        for intf in self._interface_data:
            sd_pair = self._interface_to_subdomains[intf]
            if sd_pair[0] == sd or sd_pair[1] == sd:
                interfaces.append(intf)
        return self.sort_interfaces(interfaces)




    def subdomain_data(self, sd: pp.Grid) -> dict:
        return self._subdomain_data[sd]

    def interface_data(self, intf: pp.MortarGrid) -> dict:
        return self._interface_data[intf]


    def add_subdomains(self, new_subdomains: Union[pp.Grid, Iterable[pp.Grid]]) -> None:
        if isinstance(new_subdomains, pp.Grid):
            ng = [new_subdomains]
        else:
            ng = new_subdomains

        if any([i is j for i in ng for j in list(self._subdomain_data)]):
            raise ValueError("Grid already defined in MixedDimensionalGrid")

        for sd in ng:
            self._subdomain_data[sd] = {}

    def add_interface(
        self,
        intf: pp.MortarGrid,
        sd_pair: tuple[pp.Grid, pp.Grid],
        primary_secondary_map: sps.spmatrix,
    ) -> None:
        if len(sd_pair) != 2:
            raise ValueError("An interface should be specified by exactly two grids")

        if intf in self._interface_data:
            raise ValueError("Cannot add existing interface")

        data = {"face_cells": primary_secondary_map}

        self._interface_data[intf] = data


        if np.abs(sd_pair[0].dim - sd_pair[1].dim) < 3:
            sd_pair = self.sort_subdomain_tuple(sd_pair)
        else:
            raise ValueError("Can only handle subdomain coupling of co-dimension <= 2")

        self._interface_to_subdomains[intf] = sd_pair




    def sort_subdomains(self, subdomains: list[pp.Grid]) -> list[pp.Grid]:
        inds = self.argsort_grids(subdomains)

        sorted_subdomains = [subdomains[i] for i in inds]
        return sorted_subdomains

    def sort_subdomain_tuple(
        self, subdomains: tuple[pp.Grid, pp.Grid]
    ) -> tuple[pp.Grid, pp.Grid]:
        inds = self.argsort_grids(subdomains)
        return (subdomains[inds[0]], subdomains[inds[1]])

    def sort_interfaces(self, interfaces: list[pp.MortarGrid]) -> list[pp.MortarGrid]:
        inds = self.argsort_grids(interfaces)
        sorted_interfaces = [interfaces[i] for i in inds]
        return sorted_interfaces

    def argsort_grids(
        self, grids: Iterable[Union[pp.Grid, pp.MortarGrid]]
    ) -> np.ndarray:
        sort_inds_all: list[np.ndarray] = list()
        for dim in np.arange(self.dim_max(), -1, -1):
            inds_in_all_dims: list[int] = list()
            ids_dim: list[int] = list()
            for ind, grid in enumerate(grids):
                if grid.dim == dim:
                    inds_in_all_dims.append(ind)
                    ids_dim.append(grid.id)
            sort_inds_dim: np.ndarray = np.argsort(ids_dim)
            sorted_inds_dim: np.ndarray = np.array(inds_in_all_dims, dtype=int)[
                sort_inds_dim
            ]
            sort_inds_all.append(sorted_inds_dim)
        return np.hstack(sort_inds_all)


    def compute_geometry(self) -> None:
        for sd in self.subdomains():
            sd.compute_geometry()
            if sd.dim > 0:
                self._subdomain_boundary_grids[sd] = pp.BoundaryGrid(g=sd)

        for intf in self.interfaces():
            intf.compute_geometry()

    def copy(self) -> MixedDimensionalGrid:
        mdg_copy: pp.MixedDimensionalGrid = MixedDimensionalGrid()
        mdg_copy._subdomain_data = self._subdomain_data.copy()
        mdg_copy._interface_data = self._interface_data.copy()
        mdg_copy._interface_to_subdomains = self._interface_to_subdomains.copy()
        return mdg_copy

    def replace_subdomains_and_interfaces(
        self,
        sd_map: Optional[dict[pp.Grid, pp.Grid]] = None,
        intf_map: Optional[
            dict[
                pp.MortarGrid,
                Union[pp.MortarGrid, dict[mortar_grid.MortarSides, pp.Grid]],
            ]
        ] = None,
        tol: float = 1e-6,
    ) -> None:


        if intf_map is not None:
            for intf_old, intf_new in intf_map.items():
                if isinstance(intf_new, pp.MortarGrid):
                    side_grids = intf_new.side_grids
                else:
                    side_grids = intf_new

                intf_old.update_mortar(side_grids, tol)

        if sd_map is not None:
            for sd_old, sd_new in sd_map.items():
                data = self._subdomain_data[sd_old]
                self._subdomain_data[sd_new] = data

                for intf in self.subdomain_to_interfaces(sd_old):
                    sd_pair = self.interface_to_subdomain_pair(intf)

                    if sd_pair[0] == sd_old:
                        self._interface_to_subdomains[intf] = (sd_new, sd_pair[1])

                        intf.update_primary(sd_new, sd_old, tol)

                    elif sd_pair[1] == sd_old:
                        self._interface_to_subdomains[intf] = (sd_pair[0], sd_new)
                        intf.update_secondary(sd_new, tol)
                del self._subdomain_data[sd_old]



    def dim_min(self) -> int:
        return np.min([sd.dim for sd in self._subdomain_data.keys()])

    def dim_max(self) -> int:
        return np.max([sd.dim for sd in self._subdomain_data.keys()])



    def num_subdomains(self) -> int:
        return len(self._subdomain_data)

    def num_interfaces(self) -> int:
        return len(self._interface_data)

    def __str__(self) -> str:
        max_dim = self.subdomains(dim=self.dim_max())
        num_nodes = 0
        num_cells = 0
        for sd in max_dim:
            num_nodes += sd.num_nodes
            num_cells += sd.num_cells
        s = (
            "Mixed-dimensional grid. \n"
            f"Maximum dimension present: {self.dim_max()} \n"
            f"Minimum dimension present: {self.dim_min()} \n"
        )
        s += "Size of highest dimensional grid: Cells: " + str(num_cells)
        s += ". Nodes: " + str(num_nodes) + "\n"
        s += "In lower dimensions: \n"
        for dim in range(self.dim_max() - 1, self.dim_min() - 1, -1):
            num_nodes = 0
            num_cells = 0
            for sd in self.subdomains(dim=dim):
                num_nodes += sd.num_nodes
                num_cells += sd.num_cells

            s += (
                f"{len(list(self.subdomains(dim=dim)))} grids of dimension {dim}, with "
                f"in total {num_cells} cells and {num_nodes} nodes. \n"
            )

        s += f"Total number of interfaces: {self.num_subdomains()}\n"
        for dim in range(self.dim_max(), self.dim_min(), -1):
            num_e = 0
            nc = 0
            for mg in self.interfaces(dim=dim - 1, codim=1):
                num_e += 1
                nc += mg.num_cells

            s += (
                f"{num_e} interfaces between grids of dimension {dim} and {dim-1} with"
                f" in total {nc} cells.\n"
            )
            for mg in self.interfaces(dim=dim - 2, codim=2):
                s += f"Interface between grids of dimension {dim} and {dim-2} with"
                s += f" {mg.num_cells} cells.\n"
        return s

    def __repr__(self) -> str:
        s = (
            f"Mixed-dimensional grid containing {self.num_subdomains() } grids and "
            f"{self.num_interfaces()} interfaces.\n"
            f"Maximum dimension present: {self.dim_max()} \n"
            f"Minimum dimension present: {self.dim_min()} \n"
        )

        if self.num_subdomains() > 0:
            for dim in range(self.dim_max(), self.dim_min() - 1, -1):
                nc = 0
                num_sd = 0
                for sd in self.subdomains(dim=dim):
                    num_sd += 1
                    nc += sd.num_cells
                s += f"{num_sd} grids of dimension {dim}" f" with in total {nc} cells\n"
        if self.num_interfaces() > 0:
            for dim in range(self.dim_max(), self.dim_min(), -1):
                num_intf = 0
                num_intf_cells = 0
                for intf in self.interfaces(dim=dim - 1, codim=1):
                    num_intf += 1
                    num_intf_cells += intf.num_cells

                s += (
                    f"{num_intf} interfaces between grids of dimension {dim} and"
                    f" {dim-1} with in total {num_intf_cells} mortar cells.\n"
                )
                num_intf_codim_2 = 0
                num_intf_cells_codim_2 = 0
                for intf in self.interfaces(dim=dim - 2, codim=2):
                    num_intf_codim_2 += 1
                    num_intf_cells_codim_2 += intf.num_cells
                if num_intf_codim_2 > 0:
                    s += (
                        f"{num_intf_codim_2} interfaces between grids of dimension"
                        f" {dim} and {dim-2} with in total {num_intf_cells_codim_2}"
                        f" mortar cells.\n"
                    )

        return s
