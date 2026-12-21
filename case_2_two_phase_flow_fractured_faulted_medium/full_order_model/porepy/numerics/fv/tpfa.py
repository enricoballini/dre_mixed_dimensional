import numpy as np
import scipy.sparse as sps

import porepy as pp

import copy


class Tpfa(pp.FVElliptic):
    def __init__(self, keyword: str) -> None:
        super().__init__(keyword)

    def discretize(self, sd: pp.Grid, data: dict) -> None:
        parameter_dictionary = data[pp.PARAMETERS][self.keyword]
        matrix_dictionary = data[pp.DISCRETIZATION_MATRICES][self.keyword]

        vector_source_dim: int = parameter_dictionary.get("ambient_dimension", sd.dim)

        if sd.dim == 0:
            matrix_dictionary[self.flux_matrix_key] = sps.csr_matrix((0, sd.num_cells))
            matrix_dictionary[self.bound_flux_matrix_key] = sps.csr_matrix((0, 0))
            matrix_dictionary[self.bound_pressure_cell_matrix_key] = sps.csr_matrix(
                (0, sd.num_cells)
            )
            matrix_dictionary[self.bound_pressure_face_matrix_key] = sps.csr_matrix(
                (0, 0)
            )
            matrix_dictionary[self.vector_source_matrix_key] = sps.csr_matrix(
                (0, sd.num_cells * max(vector_source_dim, 1))
            )
            matrix_dictionary[self.bound_pressure_vector_source_matrix_key] = (
                sps.csr_matrix((0, sd.num_cells * max(vector_source_dim, 1)))
            )
            return None

        k = parameter_dictionary["second_order_tensor"]
        bnd = parameter_dictionary["bc"]

        fi_g, ci_g, sgn_g = sps.find(sd.cell_faces)

        if hasattr(sd, "periodic_face_map"):
            fi_left = sd.periodic_face_map[0]
            fi_right = sd.periodic_face_map[1]
        else:
            fi_left = np.array([], dtype=int)
            fi_right = np.array([], dtype=int)
        left_sfi, ci_left, left_sgn = sps.find(sd.cell_faces[fi_left])
        right_sfi, ci_right, right_sgn = sps.find(sd.cell_faces[fi_right])

        I_left = np.argsort(left_sfi)
        I_right = np.argsort(right_sfi)
        if not (
            np.array_equal(left_sfi[I_left], np.arange(fi_left.size))
            and np.array_equal(right_sfi[I_right], np.arange(fi_right.size))
        ):
            raise RuntimeError("Could not find correct periodic boundary mapping")
        ci_left = ci_left[I_left]
        ci_right = ci_right[I_right]
        fi_periodic = np.hstack((fi_g, fi_left, fi_right))
        ci_periodic = np.hstack((ci_g, ci_right, ci_left))
        sgn_periodic = np.hstack((sgn_g, -left_sgn, -right_sgn))

        fi = np.hstack((fi_g, fi_right, fi_left))
        ci = np.hstack((ci_g, ci_right, ci_left))
        sgn = np.hstack((sgn_g, right_sgn, left_sgn))

        n = sd.face_normals[:, fi]

        n *= sgn
        perm = k.values[::, ::, ci]

        fc_cc = sd.face_centers[::, fi] - sd.cell_centers[::, ci]

        nk = perm * n
        nk = nk.sum(axis=1)

        if data.get("Aavatsmark_transmissibilities", False):
            dist_face_cell = np.linalg.norm(fc_cc, 2, axis=0)
            t_face = np.linalg.norm(nk, 2, axis=0)
        else:
            nk *= fc_cc
            t_face = nk.sum(axis=0)
            dist_face_cell = np.power(fc_cc, 2).sum(axis=0)

        t_face = np.divide(t_face, dist_face_cell)

        t = 1 / np.bincount(fi_periodic, weights=1 / t_face)

        transmissibility = copy.deepcopy(t)


        t_full = t.copy()

        is_dir = np.logical_and(bnd.is_dir, np.logical_not(bnd.is_internal))
        is_neu = np.logical_or(bnd.is_neu, bnd.is_internal)

        bndr_ind = sd.get_all_boundary_faces()
        t_b = np.zeros(sd.num_faces)
        t_b[is_dir] = -t[is_dir]
        t_b[is_neu] = 1
        t_b = t_b[bndr_ind]
        t[is_neu] = 0

        flux = sps.coo_matrix(
            (t[fi_periodic] * sgn_periodic, (fi_periodic, ci_periodic))
        ).tocsr()

        bndr_sgn = (sd.cell_faces[bndr_ind, :]).data
        sort_id = np.argsort(sd.cell_faces[bndr_ind, :].indices)
        bndr_sgn = bndr_sgn[sort_id]
        bound_flux = sps.coo_matrix(
            (t_b * bndr_sgn, (bndr_ind, bndr_ind)), (sd.num_faces, sd.num_faces)
        ).tocsr()

        matrix_dictionary["transmissibility"] = transmissibility
        matrix_dictionary[self.flux_matrix_key] = flux
        matrix_dictionary[self.bound_flux_matrix_key] = bound_flux

        v_cell = np.zeros(fi.size)
        v_face = np.zeros(sd.num_faces)
        v_face[bnd.is_dir] = 1
        v_face[bnd.is_neu] = (
            -1 / t_full[bnd.is_neu]
        )
        v_cell[bnd.is_neu[fi]] = 1

        bound_pressure_cell = sps.coo_matrix(
            (v_cell, (fi, ci)), (sd.num_faces, sd.num_cells)
        ).tocsr()
        bound_pressure_face = sps.dia_matrix(
            (v_face, 0), (sd.num_faces, sd.num_faces)
        ).tocsr()
        matrix_dictionary[self.bound_pressure_cell_matrix_key] = bound_pressure_cell
        matrix_dictionary[self.bound_pressure_face_matrix_key] = bound_pressure_face


        vals = (t[fi_periodic] * fc_cc * sgn_periodic)[:vector_source_dim].ravel("f")

        rows = np.tile(fi_periodic, (vector_source_dim, 1)).ravel("F")
        cols = pp.fvutils.expand_indices_nd(ci_periodic, vector_source_dim)

        vector_source = sps.coo_matrix((vals, (rows, cols))).tocsr()

        matrix_dictionary[self.vector_source_matrix_key] = vector_source

        vals = np.zeros((vector_source_dim, fi.size))
        vals[:, bnd.is_neu[fi]] = fc_cc[:vector_source_dim, bnd.is_neu[fi]]
        bound_pressure_vector_source = sps.coo_matrix(
            (vals.ravel("f"), (rows, cols))
        ).tocsr()
        matrix_dictionary[self.bound_pressure_vector_source_matrix_key] = (
            bound_pressure_vector_source
        )
