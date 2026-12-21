import numpy as np
import scipy.sparse as sps

import porepy as pp


def switch_sign_if_inwards_normal(
    g: pp.Grid, nd: int, faces: np.ndarray
) -> sps.spmatrix:

    faces = np.asarray(faces)

    sgn, _ = g.signs_and_cells_of_boundary_faces(faces)

    sgn_mat = np.zeros(g.num_faces)
    sgn_mat[faces] = sgn
    sgn_mat = np.tile(sgn_mat, (nd, 1)).ravel(order="F")

    return sps.dia_matrix((sgn_mat, 0), shape=(sgn_mat.size, sgn_mat.size))


