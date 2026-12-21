from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sps

import porepy as pp
from porepy.numerics.discretization import Discretization



class Upwind(Discretization):
    def __init__(self, keyword: str = "transport", flux_array_key="darcy_flux") -> None:

        self.keyword = keyword

        self.upwind_matrix_key = "transport"
        self.bound_transport_dir_matrix_key = "rhs_dir"
        self.bound_transport_neu_matrix_key = "rhs_neu"

        self._flux_array_key = flux_array_key

    def ndof(self, sd: pp.Grid) -> int:
        return sd.num_cells

    def assemble_matrix_rhs(
        self, sd: pp.Grid, data: dict
    ) -> tuple[sps.spmatrix, np.ndarray]:
        return self.assemble_matrix(sd, data), self.assemble_rhs(sd, data)

    def assemble_matrix(self, sd: pp.Grid, data: dict) -> sps.spmatrix:
        matrix_dictionary: dict[str, sps.spmatrix] = data[pp.DISCRETIZATION_MATRICES][
            self.keyword
        ]
        upwind = matrix_dictionary[self.upwind_matrix_key]

        param_dictionary: dict = data[pp.PARAMETERS][self.keyword]
        flux_arr = param_dictionary[self._flux_array_key]
        flux_mat = sps.dia_matrix((flux_arr, 0), shape=(sd.num_faces, sd.num_faces))

        div: sps.spmatrix = pp.fvutils.scalar_divergence(sd)

        if div.shape[1] != upwind.shape[0]:
            raise ValueError(
                """Dimension mismatch in assembly of discretization term.
                                Be aware that upwinding with multiple components is only
                                supported in Ad mode.
                            """
            )
        return div * flux_mat * upwind

    def assemble_rhs(self, sd: pp.Grid, data: dict) -> np.ndarray:
        parameter_dictionary: dict[str, Any] = data[pp.PARAMETERS][self.keyword]
        matrix_dictionary: dict[str, sps.spmatrix] = data[pp.DISCRETIZATION_MATRICES][
            self.keyword
        ]

        bc_values: np.ndarray = parameter_dictionary["bc_values"]
        bc_discr_dir: sps.spmatrix = matrix_dictionary[
            self.bound_transport_dir_matrix_key
        ]
        bc_discr_neu: sps.spmatrix = matrix_dictionary[
            self.bound_transport_neu_matrix_key
        ]

        param_dictionary: dict = data[pp.PARAMETERS][self.keyword]

        flux_arr: np.ndarray = param_dictionary[self._flux_array_key]
        flux_mat = sps.dia_matrix((flux_arr, 0), shape=(sd.num_faces, sd.num_faces))

        div: sps.spmatrix = pp.fvutils.scalar_divergence(sd)
        assert bc_discr_dir.shape == bc_discr_neu.shape
        if (
            div.shape[1] != bc_discr_dir.shape[0]
            or bc_discr_dir.shape[1] != bc_values.size
        ):
            raise ValueError(
                """Dimension mismatch in assembly of rhs term.
                                Be aware that upwinding with multiple components is only
                                supported in Ad mode.
                            """
            )
        return div * (bc_discr_neu + bc_discr_dir * flux_mat) * bc_values

    def discretize(self, sd: pp.Grid, data: dict) -> None:
        parameter_dictionary: dict[str, Any] = data[pp.PARAMETERS][self.keyword]
        matrix_dictionary: dict[str, sps.spmatrix] = data[pp.DISCRETIZATION_MATRICES][
            self.keyword
        ]

        if sd.dim == 0:
            matrix_dictionary[self.upwind_matrix_key] = sps.csr_matrix((0, 1))
            matrix_dictionary[self.bound_transport_dir_matrix_key] = sps.csr_matrix(
                (0, 0)
            )
            matrix_dictionary[self.bound_transport_neu_matrix_key] = sps.csr_matrix(
                (0, 0)
            )
            return

        darcy_flux: np.ndarray = np.sign(parameter_dictionary[self._flux_array_key])

        bc: pp.BoundaryCondition = parameter_dictionary["bc"]

        pos_flux = darcy_flux >= 0
        neg_flux = np.logical_not(pos_flux)

        upstream_cell_ind = np.zeros(sd.num_faces, dtype=int)
        cf_dense = sd.cell_face_as_dense()
        upstream_cell_ind[pos_flux] = cf_dense[0, pos_flux]
        upstream_cell_ind[neg_flux] = cf_dense[1, neg_flux]

        row = np.arange(sd.num_faces)
        values = np.ones(sd.num_faces, dtype=int)


        neumann_ind = np.where(bc.is_neu)[0]

        inflow_ind = np.where(
            np.logical_and(
                bc.is_dir,
                np.logical_or(
                    np.logical_and(pos_flux, cf_dense[0] < 0),
                    np.logical_and(neg_flux, cf_dense[1] < 0),
                ),
            )
        )[0]

        delete_ind = np.sort(np.r_[neumann_ind, inflow_ind])
        row = np.delete(row, delete_ind)
        values = np.delete(values, delete_ind)
        col = np.delete(upstream_cell_ind, delete_ind)

        upstream_mat = sps.coo_matrix(
            (
                values,
                (row, col),
            ),
            shape=(sd.num_faces, sd.num_cells),
        ).tocsr()

        num_components: int = parameter_dictionary.get("num_components", 1)
        matrix_dictionary[self.upwind_matrix_key] = sps.kron(
            upstream_mat, sps.eye(num_components)
        ).tocsr()


        sgn_div = pp.fvutils.scalar_divergence(sd).sum(axis=0).A.squeeze()

        bc_discr_neu = sps.coo_matrix(
            (-sgn_div[neumann_ind], (neumann_ind, neumann_ind)),
            shape=(sd.num_faces, sd.num_faces),
        ).tocsr()
        bc_discr_dir = sps.coo_matrix(
            (-np.ones(inflow_ind.size), (inflow_ind, inflow_ind)),
            shape=(sd.num_faces, sd.num_faces),
        ).tocsr()

        matrix_dictionary[self.bound_transport_neu_matrix_key] = sps.kron(
            bc_discr_neu, sps.eye(num_components)
        ).tocsr()
        matrix_dictionary[self.bound_transport_dir_matrix_key] = sps.kron(
            bc_discr_dir, sps.eye(num_components)
        ).tocsr()


    def darcy_flux(self, sd: pp.Grid, beta, cell_apertures=None):
        if cell_apertures is None:
            face_apertures = np.ones(sd.num_faces)
        else:
            face_apertures = abs(sd.cell_faces) * cell_apertures
            r, _, _ = sps.find(sd.cell_faces)
            face_apertures = face_apertures / np.bincount(r)

        beta = np.asarray(beta)
        assert beta.size == 3

        if sd.dim == 0:
            if sd.num_faces == 0:
                dot_prod = np.zeros(0)
            else:
                dot_prod = np.dot(sd.face_normals.ravel("F"), face_apertures * beta)
            return np.atleast_1d(dot_prod)

        return np.array(
            [np.dot(n, a * beta) for n, a in zip(sd.face_normals.T, face_apertures)]
        )

