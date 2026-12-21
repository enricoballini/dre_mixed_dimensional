from __future__ import annotations

import abc
from typing import Callable, Tuple, Union

import numpy as np
import scipy.sparse as sps

import porepy as pp

from ._ad_utils import MergedOperator, wrap_discretization


__all__ = [
    "Discretization",
    "BiotAd",
    "MpsaAd",
    "GradPAd",
    "DivUAd",
    "BiotStabilizationAd",
    "MpfaAd",
    "TpfaAd",
    "MassMatrixAd",
    "UpwindAd",
    "RobinCouplingAd",
    "WellCouplingAd",
    "UpwindCouplingAd",
    "DifferentiableFVAd",
]


class Discretization(abc.ABC):
    def __init__(self) -> None:
        self._discretization: Union[
            "pp.numerics.discretization.Discretization",
            "pp.numerics.interface_laws.abstract_interface_law.AbstractInterfaceLaw",
        ]
        self.mat_dict_key: str
        self.keyword: str

        self.subdomains: list[pp.Grid]
        self.interfaces: list[pp.MortarGrid]

        self._name: str

    def __repr__(self) -> str:
        s = f"""
        Ad discretization of type {self._name}. Defined on {len(self.subdomains)}
        subdomains and {len(self.interfaces)} interfaces.
        """
        return s

    def __str__(self) -> str:
        return f"{self._name}({self.keyword})"

    @property
    def name(self) -> str:
        return self._name


class BiotAd(Discretization):
    def __init__(
        self, keyword: str, subdomains: list[pp.Grid], flow_keyword: str = "flow"
    ) -> None:
        self.subdomains = subdomains
        self._discretization = pp.Biot(keyword, flow_keyword)
        self._name = "BiotMpsa"

        self.keyword = keyword


        self.stress: MergedOperator
        self.bound_stress: MergedOperator
        self.bound_displacement_cell: MergedOperator
        self.bound_displacement_face: MergedOperator

        self.div_u: MergedOperator
        self.bound_div_u: MergedOperator
        self.grad_p: MergedOperator
        self.stabilization: MergedOperator
        self.bound_pressure: MergedOperator

        wrap_discretization(
            obj=self,
            discr=self._discretization,
            subdomains=subdomains,
            mat_dict_key=self.keyword,
        )


class MpsaAd(Discretization):
    def __init__(self, keyword: str, subdomains: list[pp.Grid]) -> None:
        self.subdomains = subdomains
        self._discretization = pp.Mpsa(keyword)
        self._name = "Mpsa"

        self.keyword = keyword


        self.stress: MergedOperator
        self.bound_stress: MergedOperator
        self.bound_displacement_cell: MergedOperator
        self.bound_displacement_face: MergedOperator

        wrap_discretization(self, self._discretization, subdomains=subdomains)


class GradPAd(Discretization):
    def __init__(self, keyword: str, subdomains: list[pp.Grid]) -> None:
        self.subdomains = subdomains
        self._discretization = pp.GradP(keyword)
        self._name = "GradP from Biot"
        self.keyword = keyword

        self.grad_p: MergedOperator

        wrap_discretization(self, self._discretization, subdomains=subdomains)


class DivUAd(Discretization):
    def __init__(
        self, keyword: str, subdomains: list[pp.Grid], mat_dict_keyword: str
    ) -> None:
        self.subdomains = subdomains
        self._discretization = pp.DivU(keyword, mat_dict_keyword)

        self._name = "DivU from Biot"
        self.keyword = mat_dict_keyword

        self.div_u: MergedOperator
        self.bound_div_u: MergedOperator

        wrap_discretization(
            self,
            self._discretization,
            subdomains=subdomains,
            mat_dict_key=mat_dict_keyword,
        )


class BiotStabilizationAd(Discretization):
    def __init__(self, keyword: str, subdomains: list[pp.Grid]) -> None:
        self.subdomains = subdomains
        self._discretization = pp.BiotStabilization(keyword)
        self._name = "Biot stabilization term"
        self.keyword = keyword

        self.stabilization: MergedOperator

        wrap_discretization(self, self._discretization, subdomains=subdomains)


class MpfaAd(Discretization):
    def __init__(self, keyword: str, subdomains: list[pp.Grid]) -> None:
        self.subdomains = subdomains
        self._discretization = pp.Mpfa(keyword)
        self._name = "Mpfa"
        self.keyword = keyword

        self.flux: MergedOperator
        self.bound_flux: MergedOperator
        self.bound_pressure_cell: MergedOperator
        self.bound_pressure_face: MergedOperator
        self.vector_source: MergedOperator
        self.bound_pressure_vector_source: MergedOperator

        wrap_discretization(self, self._discretization, subdomains=subdomains)


class TpfaAd(Discretization):
    def __init__(self, keyword: str, subdomains: list[pp.Grid]) -> None:
        self.subdomains = subdomains
        self._discretization = pp.Tpfa(keyword)
        self._name = "Tpfa"
        self.keyword = keyword

        self.flux: MergedOperator
        self.bound_flux: MergedOperator
        self.bound_pressure_cell: MergedOperator
        self.bound_pressure_face: MergedOperator
        self.vector_source: MergedOperator
        self.bound_pressure_vector_source: MergedOperator

        wrap_discretization(self, self._discretization, subdomains=subdomains)


class MassMatrixAd(Discretization):
    def __init__(self, keyword: str, subdomains: list[pp.Grid]) -> None:
        self.subdomains = subdomains
        self._discretization = pp.MassMatrix(keyword)
        self._name = "Mass matrix"
        self.keyword = keyword

        self.mass: MergedOperator
        wrap_discretization(self, self._discretization, subdomains=subdomains)


class UpwindAd(Discretization):
    def __init__(self, keyword: str, subdomains: list[pp.Grid], flux_array_key="darcy_flux") -> None:
        self.subdomains = subdomains
        self._discretization = pp.Upwind(keyword, flux_array_key)
        self._name = "Upwind"
        self.keyword = keyword

        self.upwind: MergedOperator
        self.bound_transport_dir: MergedOperator
        self.bound_transport_neu: MergedOperator

        wrap_discretization(self, self._discretization, subdomains=subdomains)


class WellCouplingAd(Discretization):
    def __init__(self, keyword: str, interfaces: list[pp.MortarGrid]) -> None:
        self.interfaces = interfaces
        self._discretization = pp.WellCoupling(keyword, primary_keyword=keyword)
        self._name = "Well interface coupling"
        self.keyword = keyword

        self.well_discr: MergedOperator
        self.well_vector_source: MergedOperator
        wrap_discretization(self, self._discretization, interfaces=interfaces)

    def __repr__(self) -> str:
        s = (
            f"Ad discretization of type {self._name}."
            f"Defined on {len(self.interfaces)} interfaces."
        )
        return s


class RobinCouplingAd(Discretization):
    def __init__(self, keyword: str, interfaces: list[pp.MortarGrid]) -> None:
        self.interfaces = interfaces
        self._discretization = pp.RobinCoupling(keyword, primary_keyword=keyword)
        self._name = "Robin interface coupling"
        self.keyword = keyword

        self.mortar_discr: MergedOperator
        self.mortar_vector_source: MergedOperator
        wrap_discretization(self, self._discretization, interfaces=interfaces)

    def __repr__(self) -> str:
        s = (
            f"Ad discretization of type {self._name}."
            f"Defined on {len(self.interfaces)} interfaces."
        )
        return s


class UpwindCouplingAd(Discretization):
    def __init__(
        self, keyword: str, interfaces: list[pp.MortarGrid], flux_array_key='darcy_flux'
    ) -> None:
        self.flux_array_key = flux_array_key
        self.interfaces = interfaces
        self._discretization = pp.UpwindCoupling(keyword, flux_array_key)
        self._name = "Upwind coupling"
        self.keyword = keyword

        self.mortar_discr: MergedOperator
        self.flux: MergedOperator
        self.upwind_primary: MergedOperator
        self.upwind_secondary: MergedOperator
        wrap_discretization(self, self._discretization, interfaces=interfaces)

    def __repr__(self) -> str:
        s = (
            f"Ad discretization of type {self._name}."
            f"Defined on {len(self.interfaces)} interfaces."
        )
        return s


class DifferentiableFVAd:
    def __init__(
        self,
        subdomains: list[pp.Grid],
        mdg: pp.MixedDimensionalGrid,
        base_discr: Union[pp.ad.MpfaAd, pp.ad.TpfaAd],
        equation_system: pp.ad.EquationSystem,
        permeability_function: Callable[[list[pp.Grid]], pp.ad.Operator],
        permeability_argument: pp.ad.Variable,
        potential: pp.ad.Variable,
        keyword: str,
    ) -> None:
        self.subdomains = subdomains
        self.mdg = mdg
        self._discretization = base_discr
        self.equation_system = equation_system
        self.keyword = keyword
        self._subdomain_projections = pp.ad.SubdomainProjections(self.subdomains)
        self._perm_function = permeability_function
        self._perm_argument: pp.ad.Variable = permeability_argument
        self._potential: pp.ad.Variable = potential

    def flux(
        self,
    ) -> pp.ad.Operator:
        ad_func = pp.ad.Function(self._flux_function, "differentiated_flux")
        return ad_func(self._potential)

    def bound_pressure_face(
        self,
    ) -> pp.ad.Operator:
        ad_func = pp.ad.Function(
            self._bound_pressure_face_function, "differentiated_bound_pressure_face"
        )
        return ad_func(self._perm_argument)

    def _flux_function(
        self,
        potential: pp.ad.AdArray,
    ) -> pp.ad.AdArray:


        base_flux = self._discretization.flux.evaluate(self.equation_system)

        flux_jac = sps.csr_matrix((base_flux.shape[0], self.equation_system.num_dofs()))

        global_permeability = self._perm_function(self.subdomains).evaluate(
            self.equation_system
        )
        sd: pp.Grid
        for sd in self.subdomains:
            transmissibility_jac, _ = self._transmissibility(sd, global_permeability)

            params = self.mdg.subdomain_data(sd)[pp.PARAMETERS][self.keyword]
            cells_of_grid = self._subdomain_projections.cell_restriction([sd]).evaluate(
                self.equation_system
            )
            potential_value = cells_of_grid * potential.val

            grad_p = sps.diags(
                pp.fvutils.scalar_divergence(sd).T * potential_value,
                shape=(sd.num_faces, sd.num_faces),
            )
            grad_p_jac = grad_p * transmissibility_jac


            is_dir = params["bc"].is_dir
            is_neu = params["bc"].is_neu

            sort_id = np.argsort(sd.cell_faces[is_dir, :].indices)
            bndr_sgn = (sd.cell_faces[is_dir, :]).data[sort_id]
            bc_values = np.zeros(sd.num_faces)
            bc_values[is_dir] = -bndr_sgn * params["bc_values"][is_dir]
            bc_value_mat = sps.diags(bc_values, shape=(sd.num_faces, sd.num_faces))

            jac_bound = bc_value_mat * transmissibility_jac

            pp.matrix_operations.zero_rows(grad_p_jac, np.where(is_neu)[0])

            face_prolongation = self._subdomain_projections.face_prolongation(
                [sd]
            ).evaluate(self.equation_system)
            flux_jac += face_prolongation * grad_p_jac
            flux_jac += face_prolongation * jac_bound

            if "vector_source" in params and sd.dim > 0:
                fi, ci, sgn, fc_cc = self._geometry_information(sd)
                vector_source = params["vector_source"]
                vector_source_dim = params.get("ambient_dimension", sd.dim)
                vals = (fc_cc * sgn)[:vector_source_dim].ravel("F")
                rows = np.tile(fi, (vector_source_dim, 1)).ravel("F")
                cols = pp.fvutils.expand_indices_nd(ci, vector_source_dim)
                vector_source_val = (
                    sps.coo_matrix((vals, (rows, cols))).tocsr() * vector_source
                )
                vector_source_mat = sps.diags(
                    vector_source_val,
                    shape=(sd.num_faces, sd.num_faces),
                )
                vector_source_jac = vector_source_mat * transmissibility_jac
                pp.matrix_operations.zero_rows(
                    vector_source_jac, np.where(params["bc"].is_neu)[0]
                )
                flux_jac += face_prolongation * vector_source_jac

        flux_jac += base_flux * potential.jac

        block_val = base_flux * potential.val

        flux = pp.ad.AdArray(block_val, flux_jac)
        return flux

    def _bound_pressure_face_function(
        self,
        perm_argument: pp.ad.AdArray,
    ) -> pp.ad.AdArray:


        base_bound_pressure_face = self._discretization.bound_pressure_face.evaluate(
            self.equation_system
        )
        bound_pressure_face_jac = sps.csr_matrix(
            (base_bound_pressure_face.shape[0], self.equation_system.num_dofs())
        )

        projections = pp.ad.SubdomainProjections(self.subdomains)

        global_permeability = self._perm_function(self.subdomains).evaluate(
            self.equation_system
        )

        sd: pp.Grid
        for sd in self.subdomains:
            params: dict = self.mdg.subdomain_data(sd)[pp.PARAMETERS][self.keyword]
            transmissibility_jac, inverse_sum_squared = self._transmissibility(
                sd, global_permeability
            )

            v_face = np.zeros(sd.num_faces)
            is_neu = params["bc"].is_neu

            v_face[is_neu] = inverse_sum_squared[is_neu]
            d_face2boundp_d_t = sps.diags(v_face, shape=(sd.num_faces, sd.num_faces))
            jac_bound_pressure_face = d_face2boundp_d_t * transmissibility_jac

            face_prolongation = projections.face_prolongation([sd]).evaluate(
                self.equation_system
            )
            bound_pressure_face_jac += face_prolongation * jac_bound_pressure_face

        bound_pressure = pp.ad.AdArray(
            base_bound_pressure_face, bound_pressure_face_jac
        )
        return bound_pressure

    def _geometry_information(
        self, g: pp.Grid
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        fi, ci, sgn = sps.find(g.cell_faces)

        fc_cc = g.face_centers[::, fi] - g.cell_centers[::, ci]
        return fi, ci, sgn, fc_cc

    def _transmissibility(
        self, g: pp.Grid, global_permeability: pp.ad.AdArray
    ) -> Union[sps.csr_matrix, np.ndarray]:
        fi, ci, sgn, fc_cc = self._geometry_information(g)
        sz = fi.size

        n = g.face_normals[:, fi]
        n *= sgn
        n_dist = n * fc_cc
        dist_face_cell = np.power(fc_cc, 2).sum(axis=0)


        cell_2_one_sided_face = sps.coo_matrix(
            (np.ones(sz), (np.arange(sz), ci)),
            shape=(sz, g.num_cells),
        ).tocsr()

        cells_of_grid = self._subdomain_projections.cell_restriction([g]).evaluate(
            self.equation_system
        )
        k_one_sided = cell_2_one_sided_face * cells_of_grid * global_permeability

        normals_over_distance = np.divide(n_dist.sum(axis=0), dist_face_cell)
        t_one_sided = (
            sps.dia_matrix((normals_over_distance, 0), shape=(sz, sz)) * k_one_sided
        )

        sum_cell_face_pair_to_face = sps.coo_matrix(
            (np.ones(sz), (fi, np.arange(sz))), shape=(g.num_faces, sz)
        ).tocsr()

        inverse_sum_squared = (sum_cell_face_pair_to_face * (1 / t_one_sided.val)) ** 2

        face_transmissibility_squared = sps.dia_matrix(
            (1 / inverse_sum_squared, 0), shape=(g.num_faces, g.num_faces)
        )
        hf_vals = np.power(t_one_sided.val, -2)
        half_face_transmissibility_inv_squared = sps.coo_matrix(
            (hf_vals, (fi, np.arange(sz))), shape=(g.num_faces, sz)
        ).tocsr()
        d_transmissibility_d_t = (
            face_transmissibility_squared * half_face_transmissibility_inv_squared
        )
        d_t_d_k = sps.dia_matrix((normals_over_distance, 0), shape=(sz, sz))

        transmissibility_jac = d_transmissibility_d_t * d_t_d_k * k_one_sided.jac
        return transmissibility_jac, inverse_sum_squared
