from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sps

import porepy as pp

from .operators import Operator, SparseArray

__all__ = [
    "MortarProjections",
    "Divergence",
    "Trace",
    "SubdomainProjections",
]


class SubdomainProjections(Operator):
    def __init__(
        self,
        subdomains: list[pp.Grid],
        dim: int = 1,
    ) -> None:

        self._name = "SubdomainProjection"
        self.dim = dim
        self._is_scalar: bool = dim == 1

        if len(set(subdomains)) < len(subdomains):
            raise ValueError("Subdomains must be unique")

        self._num_grids: int = len(subdomains)

        self._tot_num_cells: int = sum([g.num_cells for g in subdomains])
        self._tot_num_faces: int = sum([g.num_faces for g in subdomains])

        self._cell_projection, self._face_projection = _subgrid_projections(
            subdomains, self.dim
        )

    def cell_restriction(self, subdomains: list[pp.Grid]) -> SparseArray:
        if not isinstance(subdomains, list):
            raise ValueError(self._error_message())

        if len(subdomains) > 0:
            mat = sps.bmat([[self._cell_projection[g].T] for g in subdomains]).tocsr()
        else:
            mat = sps.csr_matrix((0, self._tot_num_cells * self.dim))
        return pp.ad.SparseArray(mat, name="CellRestriction")

    def cell_prolongation(self, subdomains: list[pp.Grid]) -> SparseArray:
        if not isinstance(subdomains, list):
            raise ValueError(self._error_message())
        if len(subdomains) > 0:
            mat = sps.bmat([[self._cell_projection[g] for g in subdomains]]).tocsc()
        else:
            mat = sps.csc_matrix((self._tot_num_cells * self.dim, 0))
        return pp.ad.SparseArray(mat, name="CellProlongation")


    def face_prolongation(self, subdomains: list[pp.Grid]) -> SparseArray:
        if len(subdomains) > 0:
            mat = sps.bmat([[self._face_projection[g] for g in subdomains]]).tocsc()
        else:
            mat = sps.csc_matrix((self._tot_num_faces * self.dim, 0))
        return pp.ad.SparseArray(mat, name="FaceProlongation")

    def __repr__(self) -> str:
        s = (
            f"Restriction and prolongation operators for {self._num_grids}"
            " unique subdomains\n"
            f"Aimed at variables with dimension {self.dim}\n"
        )
        return s

    def _error_message(self):
        return "Argument should be a subdomain grid or a list of subdomain grids"


class MortarProjections(Operator):
    def __init__(
        self,
        mdg: pp.MixedDimensionalGrid,
        subdomains: list[pp.Grid],
        interfaces: list[pp.MortarGrid],
        dim: int = 1,
    ) -> None:
        self._name = "MortarProjection"
        self._num_edges: int = len(interfaces)
        self.dim: int = dim

        cell_projection, face_projection = _subgrid_projections(subdomains, self.dim)


        mortar_to_primary_int, mortar_to_primary_avg = [], []
        primary_to_mortar_int, primary_to_mortar_avg = [], []

        mortar_to_secondary_int, mortar_to_secondary_avg = [], []
        secondary_to_mortar_int, secondary_to_mortar_avg = [], []


        def zero_matrices(sz_mortar, sz_tot):
            m2g = pp.matrix_operations.optimized_compressed_storage(
                sps.csr_matrix((sz_tot, sz_mortar))
            )
            g2m = pp.matrix_operations.optimized_compressed_storage(
                sps.csr_matrix((sz_mortar, sz_tot))
            )
            return m2g, g2m

        if len(interfaces) > 0:
            for intf in interfaces:
                g_primary, g_secondary = mdg.interface_to_subdomain_pair(intf)
                assert isinstance(intf, pp.MortarGrid)
                if (
                    g_primary.dim != intf.dim + intf.codim
                ) or g_secondary.dim != intf.dim:
                    raise NotImplementedError("Non-standard interface.")
                if g_primary in subdomains:
                    primary_projection = (
                        face_projection[g_primary]
                        if intf.codim < 2
                        else cell_projection[g_primary]
                    )

                    mortar_to_primary_int.append(
                        pp.matrix_operations.optimized_compressed_storage(
                            primary_projection * intf.mortar_to_primary_int(dim)
                        )
                    )
                    mortar_to_primary_avg.append(
                        pp.matrix_operations.optimized_compressed_storage(
                            primary_projection * intf.mortar_to_primary_avg(dim)
                        )
                    )

                    primary_to_mortar_int.append(
                        pp.matrix_operations.optimized_compressed_storage(
                            intf.primary_to_mortar_int(dim) * primary_projection.T
                        )
                    )
                    primary_to_mortar_avg.append(
                        pp.matrix_operations.optimized_compressed_storage(
                            intf.primary_to_mortar_avg(dim) * primary_projection.T
                        )
                    )
                else:
                    sz_mortar = intf.num_cells * dim
                    if len(subdomains) == 0:
                        sz_tot = 0
                    else:
                        grid_entity = "num_faces" if intf.codim < 2 else "num_cells"
                        sz_tot = (
                            sum([getattr(sd, grid_entity) for sd in subdomains]) * dim
                        )
                    m2p, p2m = zero_matrices(sz_mortar, sz_tot)
                    mortar_to_primary_int.append(m2p)
                    mortar_to_primary_avg.append(m2p)
                    primary_to_mortar_int.append(p2m)
                    primary_to_mortar_avg.append(p2m)

                if g_secondary in subdomains:
                    mortar_to_secondary_int.append(
                        pp.matrix_operations.optimized_compressed_storage(
                            cell_projection[g_secondary]
                            * intf.mortar_to_secondary_int(dim)
                        )
                    )
                    mortar_to_secondary_avg.append(
                        pp.matrix_operations.optimized_compressed_storage(
                            cell_projection[g_secondary]
                            * intf.mortar_to_secondary_avg(dim)
                        )
                    )


                    secondary_to_mortar_int.append(
                        pp.matrix_operations.optimized_compressed_storage(
                            intf.secondary_to_mortar_int(dim).tocsr()
                            * cell_projection[g_secondary].T
                        )
                    )
                    secondary_to_mortar_avg.append(
                        pp.matrix_operations.optimized_compressed_storage(
                            intf.secondary_to_mortar_avg(dim).tocsr()
                            * cell_projection[g_secondary].T
                        )
                    )
                else:
                    sz_mortar = intf.num_cells * dim
                    if len(subdomains) == 0:
                        sz_tot = 0
                    else:
                        sz_tot = sum([sd.num_cells for sd in subdomains]) * dim
                    m2s, s2m = zero_matrices(sz_mortar, sz_tot)
                    mortar_to_secondary_int.append(m2s)
                    mortar_to_secondary_avg.append(m2s)
                    secondary_to_mortar_int.append(s2m)
                    secondary_to_mortar_avg.append(s2m)

        else:
            num_cells_lower_dimension = sum([g.num_cells for g in subdomains]) * dim
            num_faces_higher_dimension = sum([g.num_faces for g in subdomains]) * dim

            to_face = sps.csc_matrix((num_faces_higher_dimension, 0))
            from_face = sps.csr_matrix((0, num_faces_higher_dimension))
            to_cells = sps.csc_matrix((num_cells_lower_dimension, 0))
            from_cells = sps.csr_matrix((0, num_cells_lower_dimension))

            mortar_to_primary_int.append(to_face)
            mortar_to_primary_avg.append(to_face)

            primary_to_mortar_int.append(from_face)
            primary_to_mortar_avg.append(from_face)

            mortar_to_secondary_int.append(to_cells)
            mortar_to_secondary_avg.append(to_cells)

            secondary_to_mortar_int.append(from_cells)
            secondary_to_mortar_avg.append(from_cells)

        def bmat(matrices, name):
            block_matrix = pp.matrix_operations.optimized_compressed_storage(
                sps.bmat(matrices)
            )
            return SparseArray(block_matrix, name=name)

        self.mortar_to_primary_int = bmat(
            [mortar_to_primary_int], name="MortarToPrimaryInt"
        )
        self.mortar_to_primary_avg = bmat(
            [mortar_to_primary_avg], name="MortarToPrimaryAvg"
        )
        self.mortar_to_secondary_int = bmat(
            [mortar_to_secondary_int], name="MortarToSecondaryInt"
        )
        self.mortar_to_secondary_avg = bmat(
            [mortar_to_secondary_avg], name="MortarToSecondaryAvg"
        )

        self.primary_to_mortar_int = bmat(
            [[m] for m in primary_to_mortar_int], name="PrimaryToMortarInt"
        )
        self.primary_to_mortar_avg = bmat(
            [[m] for m in primary_to_mortar_avg], name="PrimaryToMortarAvg"
        )
        self.secondary_to_mortar_int = bmat(
            [[m] for m in secondary_to_mortar_int], name="SecondaryToMortarInt"
        )
        self.secondary_to_mortar_avg = bmat(
            [[m] for m in secondary_to_mortar_avg], name="SecondaryToMortarAvg"
        )

        mats = []
        for intf in interfaces:
            assert isinstance(intf, pp.MortarGrid)
            mats.append(intf.sign_of_mortar_sides(dim))
        if len(interfaces) == 0:
            self.sign_of_mortar_sides = SparseArray(
                sps.bmat([[None]]), name="SignOfMortarSides"
            )
        else:
            self.sign_of_mortar_sides = SparseArray(
                sps.block_diag(mats), name="SignOfMortarSides"
            )

    def __repr__(self) -> str:
        s = (
            f"Mortar projection for {self._num_edges} interfaces\n"
            f"Aimed at variables with dimension {self.dim}\n"
            f"Projections to primary have dimensions {self.mortar_to_primary_avg.shape}\n"
            f"Projections to secondary have dimensions {self.mortar_to_secondary_avg.shape}\n"
        )
        return s




class Trace(Operator):
    def __init__(
        self,
        subdomains: list[pp.Grid],
        dim: int = 1,
        name: Optional[str] = None,
    ):
        super().__init__(name=name)

        self.grids = subdomains
        self.dim: int = dim
        self._is_scalar: bool = dim == 1
        self._num_grids: int = len(subdomains)

        cell_projections, face_projections = _subgrid_projections(subdomains, self.dim)

        trace: list[sps.spmatrix] = []
        inv_trace: list[sps.spmatrix] = []

        if len(subdomains) > 0:
            for sd in subdomains:
                if self._is_scalar:
                    div = np.abs(pp.fvutils.scalar_divergence(sd))

                    trace.append(div.T * cell_projections[sd].T)
                    inv_trace.append(div * face_projections[sd].T)
                else:
                    raise NotImplementedError("kronecker")
        else:
            trace = [sps.csr_matrix((0, 0))]
            inv_trace = [sps.csr_matrix((0, 0))]
        self.trace = SparseArray(sps.bmat([[m] for m in trace]).tocsr())
        self.inv_trace = SparseArray(sps.bmat([[m] for m in inv_trace]).tocsr())

    def __repr__(self) -> str:
        s = (
            f"Trace operator for {self._num_grids} subdomains\n"
            f"Aimed at variables with dimension {self.dim}\n"
            f"Projection from grid to mortar has dimensions {self.trace}\n"
        )
        return s

    def __str__(self) -> str:
        s = "Trace"
        if self._name is not None:
            s += f" named {self._name}"
        return s


class Divergence(Operator):
    def __init__(
        self,
        subdomains: list[pp.Grid],
        dim: int = 1,
        name: Optional[str] = None,
    ):
        super().__init__(subdomains=subdomains, name=name)

        self.dim: int = dim

    def __repr__(self) -> str:
        s = (
            f"Divergence for vector field of size {self.dim}"
            f" defined on {len(self.subdomains)} subdomains\n"
        )

        num_faces = 0
        num_cells = 0
        for g in self.subdomains:
            num_faces += g.num_faces * self.dim
            num_cells += g.num_cells * self.dim
        s += f"The total size of the matrix is ({num_cells}, {num_faces}).\n"

        return s

    def __str__(self) -> str:
        s = "Divergence "
        if self._name is not None:
            s += f"named {self._name}"
        return s

    def parse(self, mdg: pp.MixedDimensionalGrid) -> sps.spmatrix:
        if self.dim == 1:
            mat = [pp.fvutils.scalar_divergence(sd) for sd in self.subdomains]
        else:
            mat = [
                sps.kron(pp.fvutils.scalar_divergence(sd), sps.eye(self.dim))
                for sd in self.subdomains
            ]
        matrix = sps.block_diag(mat)
        return matrix


def _subgrid_projections(
    subdomains: list[pp.Grid], dim: int
) -> tuple[dict[pp.Grid, sps.spmatrix], dict[pp.Grid, sps.spmatrix]]:
    face_projection: dict[pp.Grid, np.ndarray] = {}
    cell_projection: dict[pp.Grid, np.ndarray] = {}
    if len(subdomains) == 0:
        return cell_projection, face_projection

    tot_num_faces = np.sum([g.num_faces for g in subdomains]) * dim
    tot_num_cells = np.sum([g.num_cells for g in subdomains]) * dim

    face_offset = 0
    cell_offset = 0

    for sd in subdomains:
        cell_ind = cell_offset + pp.fvutils.expand_indices_nd(
            np.arange(sd.num_cells), dim
        )
        cell_sz = sd.num_cells * dim

        cell_projection[sd] = sps.coo_matrix(
            (np.ones(cell_sz), (cell_ind, np.arange(cell_sz))),
            shape=(tot_num_cells, cell_sz),
        ).tocsc()
        cell_offset = cell_ind[-1] + 1

        face_ind = face_offset + pp.fvutils.expand_indices_nd(
            np.arange(sd.num_faces), dim
        )
        face_sz, cell_sz = sd.num_faces * dim, sd.num_cells * dim
        face_projection[sd] = sps.coo_matrix(
            (np.ones(face_sz), (face_ind, np.arange(face_sz))),
            shape=(tot_num_faces, face_sz),
        ).tocsc()

        if sd.dim > 0:
            face_offset = face_ind[-1] + 1

    return cell_projection, face_projection
