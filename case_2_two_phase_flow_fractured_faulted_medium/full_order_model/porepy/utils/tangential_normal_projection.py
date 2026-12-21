from __future__ import annotations

from typing import Optional

import numpy as np

import porepy as pp


class TangentialNormalProjection:
    def __init__(self, normals, dim=None):
        if dim is None:
            dim = normals.shape[0]

        normals = normals / np.linalg.norm(normals, axis=0)

        self.num_vecs = normals.shape[1]
        self.dim = dim

        basis, normal = self._decompose_vector(normals)

        basis = basis.reshape((dim, dim, self.num_vecs))
        self.tangential_basis = basis[:, :-1, :]

        self.projection = self._invert_3d_matrix(basis)
        self.normals = normal







    def _decompose_vector(self, nc):
        if self.dim == 3:
            t1 = np.random.rand(self.dim, 1) * np.ones(self.num_vecs)
            t2 = np.random.rand(self.dim, 1) * np.ones(self.num_vecs)
            normal, tc1, tc2 = self._gram_schmidt(nc, t1, t2)
            basis = np.hstack([tc1, tc2, normal])
        else:
            t1 = np.random.rand(self.dim, 1) * np.ones(self.num_vecs)
            normal, tc1 = self._gram_schmidt(nc, t1)
            basis = np.hstack([tc1, normal])
        return basis, normal

    def _gram_schmidt(self, u1, u2, u3=None):
        u1 = u1 / np.sqrt(np.sum(u1**2, axis=0))

        u2 = u2 - np.sum(u2 * u1, axis=0) * u1
        u2 = u2 / np.sqrt(np.sum(u2**2, axis=0))

        if u3 is None:
            return u1, u2
        u3 = u3 - np.sum(u3 * u1, axis=0) * u1 - np.sum(u3 * u2, axis=0) * u2
        u3 = u3 / np.sqrt(np.sum(u3**2, axis=0))

        return u1, u2, u3

    def _invert_3d_matrix(self, M):
        M_inv = np.zeros(M.shape)
        for i in range(M.shape[-1]):
            M_inv[:, :, i] = np.linalg.inv(M[:, :, i])
        return M_inv


def set_local_coordinate_projections(
    mdg: pp.MixedDimensionalGrid, interfaces: Optional[list[pp.MortarGrid]] = None
) -> None:
    if interfaces is None:
        interfaces = mdg.interfaces(dim=mdg.dim_max() - 1)

    for intf in interfaces:
        if not intf.dim == (mdg.dim_max() - 1):
            continue

        sd_primary, sd_secondary = mdg.interface_to_subdomain_pair(intf)

        faces_on_surface = intf.primary_to_mortar_int().tocsr().indices

        sgn, _ = sd_primary.signs_and_cells_of_boundary_faces(faces_on_surface)

        unit_normal = sd_primary.face_normals[: sd_primary.dim] / sd_primary.face_areas
        unit_normal[:, faces_on_surface] *= sgn


        unit_normal[:, intf._ind_face_on_other_side] = 0

        outwards_unit_vector_mortar = intf.primary_to_mortar_int().dot(unit_normal.T).T
        normal_lower = (
            intf.mortar_to_secondary_int().dot(outwards_unit_vector_mortar.T).T
        )

        projection = pp.TangentialNormalProjection(normal_lower)

        d_l = mdg.subdomain_data(sd_secondary)
        d_l["tangential_normal_projection"] = projection
