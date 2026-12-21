from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sps

import porepy as pp
from porepy.numerics.interface_laws.abstract_interface_law import AbstractInterfaceLaw




class UpwindCoupling(AbstractInterfaceLaw):
    def __init__(self, keyword: str, flux_array_key="pick one") -> None:
        super().__init__(keyword)


        self.trace_primary_matrix_key = "trace"
        self.inv_trace_primary_matrix_key = "inv_trace"
        self.upwind_primary_matrix_key = "upwind_primary"
        self.upwind_secondary_matrix_key = "upwind_secondary"
        self.flux_matrix_key = "flux"
        self.mortar_discr_matrix_key = "mortar_discr"

        self._flux_array_key = flux_array_key

    def key(self) -> str:
        return self.keyword + "_"


    def ndof(self, intf: pp.MortarGrid) -> int:
        return intf.num_cells

    def discretize(
        self,
        sd_primary: pp.Grid,
        sd_secondary: pp.Grid,
        intf: pp.MortarGrid,
        data_primary: Dict,
        data_secondary: Dict,
        data_intf: Dict,
    ) -> None:
        if sd_primary.dim - sd_secondary.dim not in [1, 2]:
            raise ValueError(
                "Implementation is only valid for grids one dimension apart."
            )

        matrix_dictionary = data_intf[pp.DISCRETIZATION_MATRICES][self.keyword]

        lam_flux: np.ndarray = np.sign(
            data_intf[pp.PARAMETERS][self.keyword][self._flux_array_key]
        )

        inv_trace_h = np.abs(pp.fvutils.scalar_divergence(sd_primary))
        trace_h = inv_trace_h.T

        matrix_dictionary[self.inv_trace_primary_matrix_key] = inv_trace_h
        matrix_dictionary[self.trace_primary_matrix_key] = trace_h


        flag = (lam_flux > 0).astype(float)
        not_flag = 1 - flag

        upwind_from_primary = sps.diags(flag)
        upwind_from_secondary = sps.diags(not_flag)

        flux = sps.diags(lam_flux)

        matrix_dictionary[self.upwind_primary_matrix_key] = upwind_from_primary
        matrix_dictionary[self.upwind_secondary_matrix_key] = upwind_from_secondary
        matrix_dictionary[self.flux_matrix_key] = flux

        matrix_dictionary[self.mortar_discr_matrix_key] = sps.eye(intf.num_cells)

    def assemble_matrix_rhs(
        self,
        sd_primary: pp.Grid,
        sd_secondary: pp.Grid,
        intf: pp.MortarGrid,
        data_primary: Dict,
        data_secondary: Dict,
        data_intf,
        matrix: sps.spmatrix,
    ) -> Tuple[sps.spmatrix, np.ndarray]:

        matrix_dictionary: Dict[str, sps.spmatrix] = data_intf[
            pp.DISCRETIZATION_MATRICES
        ][self.keyword]

        dof = np.array([matrix[0, 0].shape[1], matrix[1, 1].shape[1], intf.num_cells])
        cc = np.array([sps.coo_matrix((i, j)) for i in dof for j in dof])
        cc = cc.reshape((3, 3))

        trace_primary: sps.spmatrix = matrix_dictionary[self.trace_primary_matrix_key]
        inv_trace_primary: sps.spmatrix = matrix_dictionary[
            self.inv_trace_primary_matrix_key
        ]

        upwind_primary: sps.spmatrix = matrix_dictionary[self.upwind_primary_matrix_key]
        upwind_secondary: sps.spmatrix = matrix_dictionary[
            self.upwind_secondary_matrix_key
        ]
        flux: sps.spmatrix = matrix_dictionary[self.flux_matrix_key]

        mortar_discr: sps.spmatrix = matrix_dictionary[self.mortar_discr_matrix_key]

        lam_flux: np.ndarray = np.abs(
            data_intf[pp.PARAMETERS][self.keyword][self._flux_array_key]
        )
        scaling = sps.dia_matrix((lam_flux, 0), shape=(intf.num_cells, intf.num_cells))


        cc[0, 2] = inv_trace_primary * intf.mortar_to_primary_int()

        cc[1, 2] = -intf.mortar_to_secondary_int()

        cc[2, 0] = (
            scaling
            * flux
            * upwind_primary
            * intf.primary_to_mortar_avg()
            * trace_primary
        )

        cc[2, 1] = scaling * flux * upwind_secondary * intf.secondary_to_mortar_avg()

        cc[2, 2] = -mortar_discr

        if sd_primary == sd_secondary:
            cc = np.array([np.sum(cc, axis=(0, 1))])

        rhs = np.array(
            [np.zeros(dof[0]), np.zeros(dof[1]), np.zeros(dof[2])], dtype=object
        )
        if rhs.ndim == 2:
            rhs = rhs.ravel()

        matrix += cc
        return matrix, rhs

