from __future__ import annotations

from typing import Any, Callable, Generator, Optional

import numpy as np
import scipy.sparse as sps

import porepy as pp


class SubcellTopology:
    def __init__(self, sd):
        self.sd = sd

        sd.cell_faces.sort_indices()
        face_ind, cell_ind = sd.cell_faces.nonzero()
        num_face_nodes = np.diff(sd.face_nodes.indptr)

        cells_duplicated = pp.matrix_operations.rldecode(
            cell_ind, num_face_nodes[face_ind]
        )
        faces_duplicated = pp.matrix_operations.rldecode(
            face_ind, num_face_nodes[face_ind]
        )
        M = sps.coo_matrix(
            (np.ones(face_ind.size), (face_ind, np.arange(face_ind.size))),
            shape=(face_ind.max() + 1, face_ind.size),
        )
        nodes_duplicated = sd.face_nodes * M
        nodes_duplicated = nodes_duplicated.indices

        face_nodes_indptr = sd.face_nodes.indptr
        face_nodes_indices = sd.face_nodes.indices
        face_nodes_data = np.arange(face_nodes_indices.size) + 1
        sub_face_mat = sps.csc_matrix(
            (face_nodes_data, face_nodes_indices, face_nodes_indptr)
        )
        sub_faces = sub_face_mat * M
        sub_faces = (sub_faces.data - 1).astype(int)

        if hasattr(sd, "periodic_face_map"):
            sorted_left = np.sort(sd.periodic_face_map[0])
            sorted_right = np.sort(sd.periodic_face_map[1])
            if not np.allclose(sorted_left, sd.periodic_face_map[0]):
                raise NotImplementedError(
                    "Can not create subcell topology for periodic faces that are not sorted"
                )
            if not np.allclose(sorted_right, sd.periodic_face_map[1]):
                raise NotImplementedError(
                    "Can not create subcell topology for periodic faces that are not sorted"
                )
            left_subfaces = np.where(
                np.isin(faces_duplicated, sd.periodic_face_map[0])
            )[0]
            right_subfaces = np.where(
                np.isin(faces_duplicated, sd.periodic_face_map[1])
            )[0]
            left_subfaces = left_subfaces[np.argsort(faces_duplicated[left_subfaces])]
            right_subfaces = right_subfaces[
                np.argsort(faces_duplicated[right_subfaces])
            ]

            for i in range(right_subfaces.size):
                nodes_duplicated = np.where(
                    nodes_duplicated == nodes_duplicated[right_subfaces[i]],
                    nodes_duplicated[left_subfaces[i]],
                    nodes_duplicated,
                )
            sub_faces[right_subfaces] = sub_faces[left_subfaces]

        idx = np.lexsort(
            (sub_faces, faces_duplicated, nodes_duplicated, cells_duplicated)
        )
        self.nno = nodes_duplicated[idx]
        self.cno = cells_duplicated[idx]
        self.fno = faces_duplicated[idx]
        self.subfno = sub_faces[idx].astype(int)
        self.subhfno = np.arange(idx.size, dtype=">i4")
        self.num_cno = self.cno.max() + 1
        self.num_nodes = self.nno.max() + 1
        _, Ia, Ic = np.unique(self.subfno, return_index=True, return_inverse=True)
        self.subfno = (
            self.subfno - np.cumsum(np.diff(np.r_[-1, self.subfno[Ia]]) - 1)[Ic]
        )

        _, unique_subfno = np.unique(self.subfno, return_index=True)

        self.num_subfno = self.subfno.max() + 1
        self.nno_unique = self.nno[unique_subfno]
        self.fno_unique = self.fno[unique_subfno]
        self.cno_unique = self.cno[unique_subfno]
        self.subfno_unique = self.subfno[unique_subfno]
        self.num_subfno_unique = self.subfno_unique.max() + 1
        self.unique_subfno = unique_subfno

    def __repr__(self):
        s = "Subcell topology with:\n"
        s += str(self.num_cno) + " cells\n"
        s += str(self.sd.num_nodes) + " nodes\n"
        s += str(self.sd.num_faces) + " faces\n"
        s += str(self.num_subfno_unique) + " unique subfaces\n"
        s += str(self.fno.size) + " subfaces before pairing face neighbors\n"
        return s

    def pair_over_subfaces(self, other):
        sgn = self.sd.cell_faces[self.fno, self.cno].A
        pair_over_subfaces = sps.coo_matrix((sgn[0], (self.subfno, self.subhfno)))
        return pair_over_subfaces * other

    def pair_over_subfaces_nd(self, other):
        nd = self.sd.dim
        sgn = self.sd.cell_faces[self.fno, self.cno].A
        pair_over_subfaces = sps.coo_matrix((sgn[0], (self.subfno, self.subhfno)))
        pair_over_subfaces_nd = sps.kron(sps.eye(nd), pair_over_subfaces)
        return pair_over_subfaces_nd * other


def compute_dist_face_cell(sd, subcell_topology, eta, return_paired=True):
    _, blocksz = pp.matrix_operations.rlencode(
        np.vstack((subcell_topology.cno, subcell_topology.nno))
    )
    dims = sd.dim

    _, cols = np.meshgrid(subcell_topology.subhfno, np.arange(dims))
    cols += pp.matrix_operations.rldecode(np.cumsum(blocksz) - blocksz[0], blocksz)
    if np.asarray(eta).size == subcell_topology.num_subfno_unique:
        eta_vec = eta[subcell_topology.subfno]
    elif np.asarray(eta).size == 1:
        eta_vec = eta * np.ones(subcell_topology.fno.size)
        bnd = np.in1d(subcell_topology.fno, sd.get_all_boundary_faces())
        eta_vec[bnd] = 0
    else:
        raise ValueError("size of eta must either be 1 or number of subfaces")
    cp = sd.face_centers[:, subcell_topology.fno] + eta_vec * (
        sd.nodes[:, subcell_topology.nno] - sd.face_centers[:, subcell_topology.fno]
    )
    dist = cp - sd.cell_centers[:, subcell_topology.cno]

    ind_ptr = np.hstack((np.arange(0, cols.size, dims), cols.size))
    mat = sps.csr_matrix((dist.ravel("F"), cols.ravel("F"), ind_ptr))

    if return_paired:
        return subcell_topology.pair_over_subfaces(mat)
    else:
        return mat


def determine_eta(sd: pp.Grid) -> float:
    if "StructuredTriangleGrid" in sd.name:
        return 1 / 3
    elif "TriangleGrid" in sd.name:
        return 1 / 3
    elif "StructuredTetrahedralGrid" in sd.name:
        return 1 / 3
    elif "TetrahedralGrid" in sd.name:
        return 1 / 3
    else:
        return 0


def find_active_indices(
    parameter_dictionary: dict[str, Any], sd: pp.Grid
) -> tuple[np.ndarray, np.ndarray]:
    specified_cells = parameter_dictionary.get("specified_cells", None)
    specified_faces = parameter_dictionary.get("specified_faces", None)
    specified_nodes = parameter_dictionary.get("specified_nodes", None)

    if (
        (specified_cells is not None)
        or (specified_faces is not None)
        or (specified_nodes is not None)
    ):
        active_cells, active_faces = pp.fvutils.cell_ind_for_partial_update(
            sd, cells=specified_cells, faces=specified_faces, nodes=specified_nodes
        )
        parameter_dictionary["active_cells"] = active_cells
        parameter_dictionary["active_faces"] = active_faces
    else:
        active_cells = np.arange(sd.num_cells)
        active_faces = np.arange(sd.num_faces)
        parameter_dictionary["active_cells"] = active_cells
        parameter_dictionary["active_faces"] = active_faces

    return active_cells, active_faces


def subproblems(
    sd: pp.Grid, max_memory: int, peak_memory_estimate: int
) -> Generator[
    tuple[pp.Grid, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None, None
]:

    if sd.dim == 0:
        loc_faces = np.ones(sd.num_faces, dtype=bool)
        loc_cells = np.ones(sd.num_cells, dtype=bool)
        loc2g_cells = np.ones(sd.num_cells, dtype=bool)
        loc2g_face = np.ones(sd.num_faces, dtype=bool)
        yield sd, loc_faces, loc_cells, loc2g_cells, loc2g_face

    num_part: int = np.ceil(peak_memory_estimate / max_memory).astype(int)

    if num_part == 1:
        yield sd, np.arange(sd.num_faces), np.arange(sd.num_cells), np.arange(
            sd.num_cells
        ), np.arange(sd.num_faces)

    else:
        part: np.ndarray = pp.partition.partition(sd, num_part)

        cn: sps.csc_matrix = sd.cell_nodes()

        for p in np.unique(part):
            cells_in_partition: np.ndarray = np.argwhere(part == p).ravel("F")

            cells_in_partition_boolean = np.zeros(sd.num_cells, dtype=bool)
            cells_in_partition_boolean[cells_in_partition] = 1

            nodes_in_partition: np.ndarray = np.squeeze(
                np.where((cn * cells_in_partition_boolean) > 0)
            )

            loc_cells, loc_faces = pp.fvutils.cell_ind_for_partial_update(
                sd, nodes=nodes_in_partition
            )

            sub_sd, l2g_faces, _ = pp.partition.extract_subgrid(sd, loc_cells)
            l2g_cells = sub_sd.parent_cell_ind

            yield sub_sd, loc_faces, cells_in_partition, l2g_cells, l2g_faces


def remove_nonlocal_contribution(
    raw_ind: np.ndarray, nd: int, *args: sps.spmatrix
) -> None:
    eliminate_ind = pp.fvutils.expand_indices_nd(raw_ind, nd)
    for mat in args:
        pp.matrix_operations.zero_rows(mat, eliminate_ind)


def expand_indices_nd(ind: np.ndarray, nd: int, direction="F") -> np.ndarray:
    dim_inds = np.arange(nd)
    dim_inds = dim_inds[:, np.newaxis]
    new_ind = nd * ind + dim_inds
    new_ind = new_ind.ravel(direction)
    return new_ind




def map_hf_2_f(fno=None, subfno=None, nd=None, sd=None):
    if sd is not None:
        s_t = SubcellTopology(sd)
        fno = s_t.fno_unique
        subfno = s_t.subfno_unique
        if nd is None:
            nd = sd.dim
    hfi = expand_indices_nd(subfno, nd)
    hf = expand_indices_nd(fno, nd)
    hf2f = sps.coo_matrix(
        (np.ones(hf.size), (hf, hfi)), shape=(hf.max() + 1, hfi.max() + 1)
    ).tocsr()
    return hf2f


def cell_vector_to_subcell(nd, sub_cell_index, cell_index):
    num_cells = cell_index.max() + 1

    rows = sub_cell_index.ravel("F")
    cols = expand_indices_nd(cell_index, nd)
    vals = np.ones(rows.size)
    mat = sps.coo_matrix(
        (vals, (rows, cols)), shape=(sub_cell_index.size, num_cells * nd)
    ).tocsr()

    return mat




def scalar_divergence(sd: pp.Grid) -> sps.csr_matrix:
    return sd.cell_faces.T.tocsr()




def scalar_tensor_vector_prod(
    sd: pp.Grid, k: pp.SecondOrderTensor, subcell_topology: SubcellTopology
) -> tuple[sps.csr_matrix, np.ndarray, np.ndarray]:

    cell_node_blocks, blocksz = pp.matrix_operations.rlencode(
        np.vstack((subcell_topology.cno, subcell_topology.nno))
    )

    nd = sd.dim

    if not np.all(blocksz == nd):
        raise AssertionError()

    _, j = np.meshgrid(subcell_topology.subhfno, np.arange(nd))
    sum_blocksz = np.cumsum(blocksz)
    j += pp.matrix_operations.rldecode(sum_blocksz - blocksz[0], blocksz)

    num_nodes = np.diff(sd.face_nodes.indptr)
    normals = sd.face_normals[:, subcell_topology.fno] / num_nodes[subcell_topology.fno]

    ind_ptr = np.hstack((np.arange(0, j.size, nd), j.size))
    normals_mat = sps.csr_matrix((normals.ravel("F"), j.ravel("F"), ind_ptr))
    k_mat = sps.csr_matrix(
        (k.values[::, ::, cell_node_blocks[0]].ravel("F"), j.ravel("F"), ind_ptr)
    )

    nk = normals_mat * k_mat

    sub_cell_ind = j[::, 0::nd]
    return nk, cell_node_blocks, sub_cell_ind


class ExcludeBoundaries:
    def __init__(self, subcell_topology, bound, nd):
        self.nd = nd
        self.bc_type = bound.bc_type

        num_subfno = subcell_topology.num_subfno_unique
        self.num_subfno = num_subfno
        self.any_rob = np.any(bound.is_rob)

        if self.bc_type == "scalar":
            self.basis_matrix = self._linear_transformation(bound.basis)
            self.robin_weight = self._linear_transformation(bound.robin_weight)

            self.exclude_neu = self._exclude_matrix(bound.is_neu)
            self.exclude_dir = self._exclude_matrix(bound.is_dir)
            self.exclude_rob = self._exclude_matrix(bound.is_rob)
            self.exclude_neu_dir = self._exclude_matrix(bound.is_neu | bound.is_dir)
            self.exclude_neu_rob = self._exclude_matrix(bound.is_neu | bound.is_rob)
            self.exclude_rob_dir = self._exclude_matrix(bound.is_rob | bound.is_dir)
            self.exclude_bnd = self._exclude_matrix(
                bound.is_rob | bound.is_dir | bound.is_neu
            )
            self.keep_neu = self._exclude_matrix(~bound.is_neu)
            self.keep_rob = self._exclude_matrix(~bound.is_rob)

        elif self.bc_type == "vectorial":
            self.basis_matrix = self._linear_transformation(bound.basis)
            self.robin_weight = self._linear_transformation(bound.robin_weight)

            self.exclude_neu = self._exclude_matrix_xyz(bound.is_neu)
            self.exclude_dir = self._exclude_matrix_xyz(bound.is_dir)
            self.exclude_rob = self._exclude_matrix_xyz(bound.is_rob)
            self.exclude_neu_dir = self._exclude_matrix_xyz(bound.is_neu | bound.is_dir)
            self.exclude_neu_rob = self._exclude_matrix_xyz(bound.is_neu | bound.is_rob)
            self.exclude_rob_dir = self._exclude_matrix_xyz(bound.is_rob | bound.is_dir)
            self.exclude_bnd = self._exclude_matrix_xyz(
                bound.is_rob | bound.is_dir | bound.is_neu
            )
            self.keep_rob = self._exclude_matrix_xyz(~bound.is_rob)
            self.keep_neu = self._exclude_matrix_xyz(~bound.is_neu)

    def _linear_transformation(self, loc_trans):
        if self.bc_type == "scalar":
            data = loc_trans
            col = np.arange(self.num_subfno)
            row = np.arange(self.num_subfno)
            return sps.coo_matrix(
                (data, (row, col)), shape=(self.num_subfno, self.num_subfno)
            ).tocsr()
        elif self.bc_type == "vectorial":
            data = loc_trans.ravel("C")
            row = np.arange(self.num_subfno * self.nd).reshape((-1, self.num_subfno))
            row = np.tile(row, (1, self.nd)).ravel("C")
            col = np.tile(np.arange(self.num_subfno * self.nd), (1, self.nd)).ravel()

            return sps.coo_matrix(
                (data, (row, col)),
                shape=(self.num_subfno * self.nd, self.num_subfno * self.nd),
            ).tocsr()
        else:
            raise AttributeError("Unknow loc_trans type: " + self.bc_type)

    def _exclude_matrix(self, ids):
        col = np.argwhere(np.logical_not(ids))
        row = np.arange(col.size)
        return sps.coo_matrix(
            (np.ones(row.size, dtype=bool), (row, col.ravel("C"))),
            shape=(row.size, self.num_subfno),
        ).tocsr()

    def _exclude_matrix_xyz(self, ids):
        col_x = np.argwhere([not it for it in ids[0]])

        col_y = np.argwhere([not it for it in ids[1]])
        col_y += self.num_subfno

        col_neu = np.append(col_x, [col_y])

        if self.nd == 3:
            col_z = np.argwhere([not it for it in ids[2]])
            col_z += 2 * self.num_subfno
            col_neu = np.append(col_neu, [col_z])

        row_neu = np.arange(col_neu.size)
        exclude_nd = sps.coo_matrix(
            (np.ones(row_neu.size), (row_neu, col_neu.ravel("C"))),
            shape=(row_neu.size, self.nd * self.num_subfno),
        ).tocsr()

        return exclude_nd

    def exclude_dirichlet(self, other, transform=True):
        exclude_dirichlet = self.exclude_dir
        if transform:
            return exclude_dirichlet * self.basis_matrix * other
        return exclude_dirichlet * other


    def exclude_neumann_robin(self, other, transform=True):
        if transform:
            return self.exclude_neu_rob * self.basis_matrix * other
        else:
            return self.exclude_neu_rob * other


    def exclude_robin_dirichlet(self, other, transform=True):
        if transform:
            return self.exclude_rob_dir * self.basis_matrix * other
        return self.exclude_rob_dir * other


    def keep_robin(self, other, transform=True):
        if transform:
            return self.keep_rob * self.basis_matrix * other
        return self.keep_rob * other



def partial_update_discretization(
    sd: pp.Grid,
    data: dict,
    keyword: str,
    discretize: Callable,
    dim: Optional[int] = None,
    scalar_cell_right: Optional[list[str]] = None,
    vector_cell_right: Optional[list[str]] = None,
    scalar_face_right: Optional[list[str]] = None,
    vector_face_right: Optional[list[str]] = None,
    scalar_cell_left: Optional[list[str]] = None,
    vector_cell_left: Optional[list[str]] = None,
    scalar_face_left: Optional[list[str]] = None,
    vector_face_left: Optional[list[str]] = None,
    second_keyword: Optional[str] = None,
) -> None:
    if scalar_cell_right is None:
        scalar_cell_right = []
    if vector_cell_right is None:
        vector_cell_right = []
    if scalar_face_right is None:
        scalar_face_right = []
    if vector_face_right is None:
        vector_face_right = []
    if scalar_cell_left is None:
        scalar_cell_left = []
    if vector_cell_left is None:
        vector_cell_left = []
    if scalar_face_left is None:
        scalar_face_left = []
    if vector_face_left is None:
        vector_face_left = []

    if dim is None:
        dim = sd.dim

    update_info = data["update_discretization"]
    update_cells = update_info.get("modified_cells", np.array([], dtype=int))
    update_faces = update_info.get("modified_faces", np.array([], dtype=int))

    cell_map = update_info.get("map_cells", sps.identity(sd.num_cells))
    face_map = update_info.get("map_faces", sps.identity(sd.num_faces))

    if len(vector_cell_left) > 0 or len(scalar_cell_left) > 0:
        update_cells = pp.partition.overlap(sd, update_cells, 1)

        passive_cells = np.setdiff1d(np.arange(sd.num_cells), update_cells)

    do_discretize = False
    _, active_faces = pp.fvutils.cell_ind_for_partial_update(
        sd, cells=update_cells, faces=update_faces
    )
    active_faces = np.unique(active_faces)

    _, cells, _ = sps.find(sd.cell_faces[active_faces])
    active_cells = np.unique(cells)
    passive_cells = np.setdiff1d(np.arange(sd.num_cells), active_cells)

    param = data[pp.PARAMETERS][keyword]
    if update_cells.size > 0:
        param["specified_cells"] = update_cells
        do_discretize = True
    if update_faces.size > 0:
        param["specified_faces"] = update_faces
        do_discretize = True

    mat_dict = data[pp.DISCRETIZATION_MATRICES][keyword]
    mat_dict_copy = {}
    for key, val in mat_dict.items():
        mat = val

        if key in scalar_cell_right:
            mat = mat * cell_map.T
        elif key in vector_cell_right:
            mat = mat * sps.kron(cell_map.T, sps.eye(dim))
        elif key in scalar_face_right:
            mat = mat * face_map.T
        elif key in vector_face_right:
            mat = mat * sps.kron(face_map.T, sps.eye(dim))
        else:
            continue

        if key in scalar_cell_left:
            mat = cell_map * mat
            pp.fvutils.remove_nonlocal_contribution(active_cells, 1, mat)
        elif key in vector_cell_left:
            mat = (sps.kron(cell_map, sps.eye(dim)) * mat).tocsr()
            pp.fvutils.remove_nonlocal_contribution(active_cells, dim, mat)
        elif key in scalar_face_left:
            mat = face_map * mat
            pp.fvutils.remove_nonlocal_contribution(active_faces, 1, mat)
        elif key in vector_face_left:
            mat = (sps.kron(face_map, sps.eye(dim)) * mat).tocsr()
            pp.fvutils.remove_nonlocal_contribution(active_faces, dim, mat)
        else:
            continue

        mat_dict_copy[key] = mat

    if do_discretize:
        discretize(sd, data)

    for key, val in data[pp.DISCRETIZATION_MATRICES][keyword].items():
        if (
            second_keyword is not None
            and key in data[pp.DISCRETIZATION_MATRICES][second_keyword].keys()
        ):
            continue

        if (
            key in data[pp.DISCRETIZATION_MATRICES][keyword].keys()
            and key in mat_dict_copy.keys()
        ):
            data[pp.DISCRETIZATION_MATRICES][keyword][key] = mat_dict_copy[key] + val

    if second_keyword is not None:
        for key, val in data[pp.DISCRETIZATION_MATRICES][second_keyword].items():
            if key in mat_dict_copy.keys():
                if key in scalar_cell_left:
                    remove_nonlocal_contribution(passive_cells, 1, val)
                elif key in vector_cell_left:
                    remove_nonlocal_contribution(passive_cells, dim, val)
                data[pp.DISCRETIZATION_MATRICES][second_keyword][key] = (
                    mat_dict_copy[key] + val
                )


def cell_ind_for_partial_update(
    sd: pp.Grid,
    cells: Optional[np.ndarray] = None,
    faces: Optional[np.ndarray] = None,
    nodes: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:

    active_faces = np.zeros(sd.num_faces, dtype=bool)

    cell_ind = np.empty(0)

    if cells is not None:

        cn = sd.cell_nodes()

        prim_cells = np.zeros(sd.num_cells, dtype=bool)
        prim_cells[cells] = 1
        active_vertexes = np.zeros(sd.num_nodes, dtype=bool)
        active_vertexes[np.squeeze(np.where(cn * prim_cells > 0))] = 1

        active_face_ind = np.squeeze(
            np.where(sd.face_nodes.transpose() * active_vertexes > 0)
        )
        active_faces[active_face_ind] = 1

        active_vertexes[np.squeeze(np.where(sd.face_nodes * active_faces > 0))] = 1

        cells_overlap = np.squeeze(np.where((cn.transpose() * active_vertexes) > 0))
        cell_ind = np.hstack((cell_ind, cells_overlap))

    if faces is not None:

        cf = sd.cell_faces
        data = np.ones_like(cf.data)
        cf = sps.csc_matrix((data, cf.indices, cf.indptr))

        primary_faces = np.zeros(sd.num_faces, dtype=bool)
        primary_faces[faces] = 1

        primary_vertex = np.zeros(sd.num_nodes, dtype=bool)
        primary_vertex[np.squeeze(np.where((sd.face_nodes * primary_faces) > 0))] = 1
        active_face_ind = np.squeeze(
            np.where((sd.face_nodes.transpose() * primary_vertex) > 0)
        )
        active_faces[active_face_ind] = 1

        active_nodes = np.zeros(sd.num_nodes, dtype=bool)
        active_nodes[np.squeeze(np.where((sd.face_nodes * active_faces) > 0))] = 1

        cn = sd.cell_nodes()

        primary_cells = np.squeeze(np.where((cn.transpose() * active_nodes) > 0))

        active_cells = np.zeros(sd.num_cells, dtype=bool)
        active_cells[primary_cells] = 1
        secondary_nodes = np.where(cn * active_cells)[0]
        active_nodes[secondary_nodes] = 1

        secondary_cells = np.where(cn.transpose() * active_nodes > 0)[0]

        cell_ind = np.hstack((cell_ind, secondary_cells))

    if nodes is not None:
        cn = sd.cell_nodes()
        active_vertexes = np.zeros(sd.num_nodes, dtype=int)
        active_vertexes[nodes] = 1

        active_cells = np.squeeze(np.where((cn.transpose() * active_vertexes) > 0))
        cell_ind = np.hstack((cell_ind, active_cells))

        num_active_face_nodes = np.array(sd.face_nodes.transpose() * active_vertexes)
        num_face_nodes = np.array(sd.face_nodes.sum(axis=0))
        active_face_ind = np.squeeze(
            np.argwhere((num_active_face_nodes == num_face_nodes).ravel("F"))
        )
        active_faces[active_face_ind] = 1

    face_ind = np.atleast_1d(np.squeeze(np.where(active_faces)))

    cell_ind.sort()
    face_ind.sort()
    return cell_ind.astype("int"), face_ind.astype("int")


def map_subgrid_to_grid(
    sd: pp.Grid,
    loc_faces: np.ndarray,
    loc_cells: np.ndarray,
    is_vector: bool,
    nd: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    if nd is None:
        nd = sd.dim

    num_faces_loc = loc_faces.size
    num_cells_loc = loc_cells.size

    if is_vector:
        face_map = sps.csr_matrix(
            (
                np.ones(num_faces_loc * nd),
                (expand_indices_nd(loc_faces, nd), np.arange(num_faces_loc * nd)),
            ),
            shape=(sd.num_faces * nd, num_faces_loc * nd),
        )

        cell_map = sps.csr_matrix(
            (
                np.ones(num_cells_loc * nd),
                (np.arange(num_cells_loc * nd), expand_indices_nd(loc_cells, nd)),
            ),
            shape=(num_cells_loc * nd, sd.num_cells * nd),
        )
    else:
        face_map = sps.csr_matrix(
            (np.ones(num_faces_loc), (loc_faces, np.arange(num_faces_loc))),
            shape=(sd.num_faces, num_faces_loc),
        )
        cell_map = sps.csr_matrix(
            (np.ones(num_cells_loc), (np.arange(num_cells_loc), loc_cells)),
            shape=(num_cells_loc, sd.num_cells),
        )
    return face_map, cell_map


def diagonal_scaling_matrix(mat: sps.spmatrix) -> sps.spmatrix:
    tmp = mat.copy()
    tmp.data = np.abs(tmp.data)
    scalings = tmp.sum(axis=1).A.ravel()
    full_scaling = sps.dia_matrix((1.0 / scalings, 0), shape=mat.shape)

    return full_scaling




def boundary_to_sub_boundary(bound, subcell_topology):
    bound = bound.copy()
    bound.is_dir = np.atleast_2d(bound.is_dir)[:, subcell_topology.fno_unique].squeeze()
    bound.is_rob = np.atleast_2d(bound.is_rob)[:, subcell_topology.fno_unique].squeeze()
    bound.is_neu = np.atleast_2d(bound.is_neu)[:, subcell_topology.fno_unique].squeeze()
    bound.is_internal = np.atleast_2d(bound.is_internal)[
        :, subcell_topology.fno_unique
    ].squeeze()
    if bound.robin_weight.ndim == 3:
        bound.robin_weight = bound.robin_weight[:, :, subcell_topology.fno_unique]
        bound.basis = bound.basis[:, :, subcell_topology.fno_unique]
    else:
        bound.robin_weight = bound.robin_weight[subcell_topology.fno_unique]
        bound.basis = bound.basis[subcell_topology.fno_unique]
    bound.num_faces = np.max(subcell_topology.subfno) + 1
    bound.bf = np.where(np.isin(subcell_topology.fno, bound.bf))[0]
    return bound




