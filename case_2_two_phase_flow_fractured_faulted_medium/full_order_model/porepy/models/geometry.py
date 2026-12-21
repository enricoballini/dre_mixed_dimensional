from __future__ import annotations

import copy
from typing import Literal, Optional, Sequence, Union

import numpy as np
import scipy.sparse as sps

import porepy as pp



class ModelGeometry:
    fracture_network: Union[pp.FractureNetwork2d, pp.FractureNetwork3d]
    well_network: pp.WellNetwork3d
    mdg: pp.MixedDimensionalGrid
    nd: int
    units: pp.Units
    params: dict


    @property
    def domain(self) -> pp.Domain:
        return self._domain


    @property
    def fractures(self) -> Union[list[pp.LineFracture], list[pp.PlaneFracture]]:
        return self._fractures



    def is_well(self, grid: pp.Grid | pp.MortarGrid) -> bool:
        if isinstance(grid, pp.Grid):
            return getattr(grid, "well_num", -1) >= 0
        elif isinstance(grid, pp.MortarGrid):
            return False
        else:
            raise ValueError("Unknown grid type.")

    def grid_type(self) -> Literal["simplex", "cartesian", "tensor_grid"]:
        return self.params.get("grid_type", "cartesian")

    def meshing_arguments(self) -> dict[str, float]:
        default_meshing_args: dict[str, float] = {"cell_size": 0.5 / self.units.m}
        return self.params.get("meshing_arguments", default_meshing_args)

    def meshing_kwargs(self) -> dict:
        meshing_kwargs = self.params.get("meshing_kwargs", None)
        if meshing_kwargs is None:
            meshing_kwargs = {}
        return meshing_kwargs

    def subdomains_to_interfaces(
        self, subdomains: list[pp.Grid], codims: list[int]
    ) -> list[pp.MortarGrid]:
        interfaces: list[pp.MortarGrid] = []
        for sd in subdomains:
            for intf in self.mdg.subdomain_to_interfaces(sd):
                if intf not in interfaces and intf.codim in codims:
                    interfaces.append(intf)
        return self.mdg.sort_interfaces(interfaces)

    def interfaces_to_subdomains(
        self, interfaces: list[pp.MortarGrid]
    ) -> list[pp.Grid]:
        subdomains: list[pp.Grid] = []
        for interface in interfaces:
            for sd in self.mdg.interface_to_subdomain_pair(interface):
                if sd not in subdomains:
                    subdomains.append(sd)
        return self.mdg.sort_subdomains(subdomains)

    def wrap_grid_attribute(
        self,
        grids: Sequence[pp.GridLike],
        attr: str,
        *,
        dim: int,
    ) -> pp.ad.DenseArray:

        if len(grids) > 0:
            if not all(hasattr(g, attr) for g in grids):
                raise ValueError(f"Grids do not have attribute {attr}")
            if not all(isinstance(getattr(g, attr), np.ndarray) for g in grids):
                raise ValueError(f"Attribute {attr} is not a ndarray")


            if dim is None:
                vals = np.hstack([getattr(g, attr).ravel("F") for g in grids])
            else:
                vals = np.hstack(
                    [np.atleast_2d(getattr(g, attr))[:dim].ravel("F") for g in grids]
                )
        else:
            vals = np.zeros(0)

        array = pp.ad.DenseArray(vals)
        array.set_name(f"Array wrapping attribute {attr} on {len(grids)} grids.")
        return array

    def basis(self, grids: Sequence[pp.GridLike], dim: int) -> list[pp.ad.SparseArray]:
        assert dim <= self.nd, "Basis functions of higher dimension than the md grid"
        basis: list[pp.ad.SparseArray] = []
        for i in range(dim):
            basis.append(self.e_i(grids, i=i, dim=dim))
        return basis

    def e_i(
        self, grids: Sequence[pp.GridLike], *, i: int, dim: int
    ) -> pp.ad.SparseArray:


        if dim is None:
            dim = self.nd

        if dim > self.nd:
            raise ValueError("Basis functions of higher dimension than the md grid")
        if i >= dim:
            raise ValueError("Basis function index out of range")

        e_i = np.zeros((dim, 1))
        e_i[i] = 1
        num_cells = sum([g.num_cells for g in grids])
        mat = sps.kron(sps.eye(num_cells), e_i)
        return pp.ad.SparseArray(mat)

    def tangential_component(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        op: pp.ad.Operator = pp.ad.sum_operator_list(
            [
                self.e_i(subdomains, i=i, dim=self.nd - 1)
                @ self.e_i(subdomains, i=i, dim=self.nd).T
                for i in range(self.nd - 1)
            ]
        )
        op.set_name("tangential_component")
        return op

    def normal_component(self, subdomains: list[pp.Grid]) -> pp.ad.SparseArray:
        e_n = self.e_i(subdomains, i=self.nd - 1, dim=self.nd)
        e_n.set_name("normal_component")
        return e_n.T



    def domain_boundary_sides(
        self, sd: pp.Grid, tol: Optional[float] = 1e-10
    ) -> pp.domain.DomainSides:
        box = copy.deepcopy(self.domain.bounding_box)
        east = np.abs(box["xmax"] - sd.face_centers[0]) <= tol
        west = np.abs(box["xmin"] - sd.face_centers[0]) <= tol
        if self.mdg.dim_max() == 1:
            north = np.zeros(sd.num_faces, dtype=bool)
            south = north.copy()
        else:
            north = np.abs(box["ymax"] - sd.face_centers[1]) <= tol
            south = np.abs(box["ymin"] - sd.face_centers[1]) <= tol
        if self.mdg.dim_max() < 3:
            top = np.zeros(sd.num_faces, dtype=bool)
            bottom = top.copy()
        else:
            top = np.abs(box["zmax"] - sd.face_centers[2]) <= tol
            bottom = np.abs(box["zmin"] - sd.face_centers[2]) <= tol
        all_bf = sd.get_boundary_faces()

        domain_sides = pp.domain.DomainSides(
            all_bf, east, west, north, south, top, bottom
        )

        return domain_sides

    def internal_boundary_normal_to_outwards(
        self,
        subdomains: list[pp.Grid],
        *,
        dim: int,
    ) -> pp.ad.Operator:
        if len(subdomains) == 0:
            sign_flipper = pp.ad.SparseArray(sps.csr_matrix((0, 0)))
        else:
            matrices = []
            for sd in subdomains:
                faces_on_fracture_surface = np.where(sd.tags["fracture_faces"])[0]
                switcher_int = pp.grid_utils.switch_sign_if_inwards_normal(
                    sd, dim, faces_on_fracture_surface
                )
                matrices.append(switcher_int)

            sign_flipper = pp.ad.SparseArray(sps.block_diag(matrices).tocsr())
        sign_flipper.set_name("Flip_normal_vectors")
        return sign_flipper

    def outwards_internal_boundary_normals(
        self,
        interfaces: list[pp.MortarGrid],
        *,
        unitary: bool,
    ) -> pp.ad.Operator:

        if len(interfaces) == 0:
            return pp.ad.DenseArray(np.zeros(0))


        primary_subdomains: list[pp.Grid] = []
        for intf in interfaces:
            primary_subdomains.append(self.mdg.interface_to_subdomain_pair(intf)[0])

        mortar_projection = pp.ad.MortarProjections(
            self.mdg, primary_subdomains, interfaces, dim=self.nd
        )
        primary_face_normals = self.wrap_grid_attribute(
            primary_subdomains, "face_normals", dim=self.nd
        )
        flip = self.internal_boundary_normal_to_outwards(
            primary_subdomains, dim=self.nd
        )
        flipped_normals = flip @ primary_face_normals
        outwards_normals = mortar_projection.primary_to_mortar_avg @ flipped_normals
        outwards_normals.set_name("outwards_internal_boundary_normals")

        if unitary:
            cell_volumes_inv = pp.ad.Scalar(1) / self.wrap_grid_attribute(
                interfaces, "cell_volumes", dim=self.nd
            )

            cell_volumes_inv_nd = pp.ad.sum_operator_list(
                [e @ cell_volumes_inv for e in self.basis(interfaces, self.nd)]
            )
            outwards_normals = cell_volumes_inv_nd * outwards_normals
            outwards_normals.set_name("unitary_outwards_internal_boundary_normals")

        return outwards_normals
