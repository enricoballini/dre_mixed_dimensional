from __future__ import annotations


import numpy as np
import scipy.sparse as sps

import porepy as pp


class FVElliptic(pp.EllipticDiscretization):
    def __init__(self, keyword):
        self.keyword = keyword

        self.flux_matrix_key = "flux"
        self.bound_flux_matrix_key = "bound_flux"
        self.bound_pressure_cell_matrix_key = "bound_pressure_cell"
        self.bound_pressure_face_matrix_key = "bound_pressure_face"
        self.vector_source_matrix_key = "vector_source"
        self.bound_pressure_vector_source_matrix_key = "bound_pressure_vector_source"

    def ndof(self, sd: pp.Grid) -> int:
        return sd.num_cells



    def assemble_matrix_rhs(
        self, sd: pp.Grid, data: dict
    ) -> tuple[sps.spmatrix, np.ndarray]:

        return self.assemble_matrix(sd, data), self.assemble_rhs(sd, data)

    def assemble_matrix(self, sd: pp.Grid, data: dict) -> sps.spmatrix:
        matrix_dictionary = data[pp.DISCRETIZATION_MATRICES][self.keyword]

        div = pp.fvutils.scalar_divergence(sd)
        flux = matrix_dictionary[self.flux_matrix_key]
        if flux.shape[0] != sd.num_faces:
            hf2f = pp.fvutils.map_hf_2_f(nd=1, sd=sd)
            flux = hf2f * flux

        M = div * flux

        return M

    def assemble_rhs(self, sd: pp.Grid, data: dict) -> np.ndarray:
        matrix_dictionary = data[pp.DISCRETIZATION_MATRICES][self.keyword]

        bound_flux = matrix_dictionary[self.bound_flux_matrix_key]
        if sd.dim > 0 and bound_flux.shape[0] != sd.num_faces:
            hf2f = pp.fvutils.map_hf_2_f(nd=1, sd=sd)
            bound_flux = hf2f * bound_flux

        parameter_dictionary = data[pp.PARAMETERS][self.keyword]

        bc_val = parameter_dictionary["bc_values"]

        div = sd.cell_faces.T

        val = -div * bound_flux * bc_val


        if "vector_source" in parameter_dictionary:
            vector_source_discr = matrix_dictionary[self.vector_source_matrix_key]
            vector_source = parameter_dictionary.get("vector_source")
            val -= div * vector_source_discr * vector_source

        return val









