from __future__ import annotations

from typing import Optional

import networkx as nx
import numpy as np
from scipy import sparse as sps

import porepy as pp
from porepy.utils import setmembership, tags
from porepy.utils.mcolon import mcolon


def split_fractures(
    mdg: pp.MixedDimensionalGrid,
    sd_pairs: dict[tuple[pp.Grid, pp.Grid], sps.spmatrix],
    **kwargs,
):

    offset = kwargs.get("offset", 0)

    for gh in mdg.subdomains():
        gh.frac_pairs = np.zeros((2, 0), dtype=np.int32)
        if gh.dim < 1:
            continue

        low_dim_neigh = []

        matrix_list = []

        for pair, matrix in sd_pairs.items():
            if gh in pair:
                other = list(set(pair).difference({gh}))[0]
                if other.dim >= gh.dim:
                    continue

                matrix_list.append(matrix)
                low_dim_neigh.append(other)


        if len(low_dim_neigh) == 0:
            continue

        face_cells_modified = split_faces(gh, matrix_list)

        for gl, matrix in zip(low_dim_neigh, face_cells_modified):
            sd_pairs[(gh, gl)] = matrix


        gl_2_gh_nodes = []
        for g in low_dim_neigh:
            source = np.atleast_2d(g.global_point_ind).astype(np.int64)
            target = np.atleast_2d(gh.global_point_ind).astype(np.int64)
            _, mapping = setmembership.ismember_rows(source, target)
            gl_2_gh_nodes.append(mapping)

        split_nodes(gh, low_dim_neigh, gl_2_gh_nodes, offset)


    [g.cell_faces.eliminate_zeros() for g in mdg.subdomains()]
    for g in mdg.subdomains():
        g.update_boundary_node_tag()

    return mdg, sd_pairs


def split_faces(gh, face_cells):
    gh.frac_pairs = np.zeros((2, 0), dtype=int)
    for i in range(len(face_cells)):
        face_id = duplicate_faces(gh, face_cells[i])
        face_cells = _update_face_cells(face_cells, face_id, i)
        if face_id.size == 0:
            continue

        n = np.reshape(gh.face_normals[:, face_id[0]], (3, 1))
        n = n / np.linalg.norm(n)
        x0 = np.reshape(gh.face_centers[:, face_id[0]], (3, 1))
        flag = update_cell_connectivity(gh, face_id, n, x0)

        if flag == 0:
            left = face_id
            right = np.arange(gh.num_faces - face_id.size, gh.num_faces)
            gh.frac_pairs = np.hstack((gh.frac_pairs, np.vstack((left, right))))

    return face_cells




def split_nodes(
    sd_primary: pp.Grid,
    sd_secondary: list[pp.Grid],
    primary_to_secondary_nodes: list[np.ndarray],
    visualization_offset: float = 0.0,
):
    nodes = np.array([], dtype=int)
    for i in range(len(sd_secondary)):
        nodes = np.append(nodes, primary_to_secondary_nodes[i])
    nodes = np.unique(nodes)

    node_count = duplicate_nodes(sd_primary, nodes, visualization_offset)

    sd_primary.num_nodes = sd_primary.num_nodes + node_count

    return True


def duplicate_faces(sd_primary: pp.Grid, face_cells: np.ndarray):
    frac_id = face_cells.nonzero()[1]
    frac_id = np.unique(frac_id)
    return _duplicate_specific_faces(sd_primary, frac_id)


def _duplicate_specific_faces(sd_primary: pp.Grid, frac_id: np.ndarray) -> np.ndarray:
    rem = tags.all_face_tags(sd_primary.tags)[frac_id]

    sd_primary.tags["fracture_faces"][frac_id[rem]] = True
    sd_primary.tags["tip_faces"][frac_id] = False

    frac_id = frac_id[~rem]
    if frac_id.size == 0:
        return frac_id

    node_start = sd_primary.face_nodes.indptr[frac_id]
    node_end = sd_primary.face_nodes.indptr[frac_id + 1]
    nodes = sd_primary.face_nodes.indices[mcolon(node_start, node_end)]

    added_node_pos = np.cumsum(node_end - node_start) + sd_primary.face_nodes.indptr[-1]
    assert added_node_pos.size == frac_id.size
    assert added_node_pos[-1] - sd_primary.face_nodes.indptr[-1] == nodes.size
    sd_primary.face_nodes.indices = np.hstack((sd_primary.face_nodes.indices, nodes))
    sd_primary.face_nodes.indptr = np.hstack(
        (sd_primary.face_nodes.indptr, added_node_pos)
    )
    sd_primary.face_nodes.data = np.hstack(
        (sd_primary.face_nodes.data, np.ones(nodes.size, dtype=bool))
    )
    sd_primary.face_nodes._shape = (
        sd_primary.num_nodes,
        sd_primary.face_nodes.shape[1] + frac_id.size,
    )
    assert sd_primary.face_nodes.indices.size == sd_primary.face_nodes.indptr[-1]

    sd_primary.num_faces += frac_id.size
    sd_primary.face_normals = np.hstack(
        (sd_primary.face_normals, sd_primary.face_normals[:, frac_id])
    )
    sd_primary.face_areas = np.append(
        sd_primary.face_areas, sd_primary.face_areas[frac_id]
    )
    sd_primary.face_centers = np.hstack(
        (sd_primary.face_centers, sd_primary.face_centers[:, frac_id])
    )

    sd_primary.tags["fracture_faces"][frac_id] = True
    sd_primary.tags["tip_faces"][frac_id] = False
    update_fields = sd_primary.tags.keys()
    update_values: list[list[np.ndarray]] = [[]] * len(update_fields)
    for i, key in enumerate(update_fields):
        if key.endswith("_faces"):
            update_values[i] = sd_primary.tags[key][frac_id]
    tags.append_tags(sd_primary.tags, update_fields, update_values)

    return frac_id


def _update_face_cells(
    face_cells: list[sps.spmatrix],
    face_id: np.ndarray,
    i: int,
    cell_id: Optional[np.ndarray] = None,
) -> list[sps.spmatrix]:

    if face_id.size == 0:
        return face_cells

    for j, f_c in enumerate(face_cells):
        assert f_c.getformat() == "csc"
        if j == i:
            f_c_sliced = pp.matrix_operations.slice_mat(f_c, face_id)
            new_indptr = f_c_sliced.indptr + f_c.indptr[-1]
            new_ind = f_c_sliced.indices
            new_data = f_c_sliced.data

            f_c.indptr = np.append(f_c.indptr, new_indptr[1:])
            f_c.indices = np.append(f_c.indices, new_ind)
            f_c.data = np.append(f_c.data, new_data)
            f_c._shape = (f_c._shape[0], f_c._shape[1] + face_id.size)

            if cell_id is not None:
                new_rows = sps.csr_matrix((cell_id.size, f_c.shape[1]), dtype=bool)
                local_cell_id = cell_id - f_c.shape[0]
                new_rows[local_cell_id, face_id] = True

                new_face_id = np.arange(f_c.shape[1] - face_id.size, f_c.shape[1])
                new_rows[local_cell_id, new_face_id] = True
                f_c = sps.vstack((f_c.tocsr(), new_rows), format="csc")
        else:
            new_indptr = f_c.indptr[-1] * np.ones(face_id.size, dtype=f_c.indptr.dtype)
            f_c.indptr = np.append(f_c.indptr, new_indptr)
            f_c._shape = (f_c._shape[0], f_c._shape[1] + face_id.size)

        face_cells[j] = f_c

    return face_cells


def update_cell_connectivity(
    g: pp.Grid, face_id: np.ndarray, normal: np.ndarray, x0: np.ndarray
) -> int:

    g.cell_faces = g.cell_faces.tocsr()
    cell_frac = g.cell_faces[face_id, :]
    cell_face_id = np.argwhere(cell_frac)

    left_cell = pp.half_space.point_inside_half_space_intersection(
        normal, x0, g.cell_centers[:, cell_face_id[:, 1]]
    )

    if np.all(left_cell) or not np.any(left_cell):
        rem = np.arange(g.cell_faces.shape[0], g.num_faces)
        remove_faces(g, rem, rem_cell_faces=False)
        return -1

    if sum(left_cell) * 2 != left_cell.size:
        raise ValueError(
            "Fractures must either be" "on boundary or completely inside domain"
        )

    col = cell_face_id[left_cell, 1]
    row = cell_face_id[left_cell, 0]
    data = np.ravel(g.cell_faces[np.ravel(face_id[row]), col])
    assert data.size == face_id.size
    cell_frac_left = sps.csr_matrix(
        (data, (row, col)), (face_id.size, g.cell_faces.shape[1])
    )

    col = cell_face_id[~left_cell, 1]
    row = cell_face_id[~left_cell, 0]
    data = np.ravel(g.cell_faces[np.ravel(face_id[row]), col])
    cell_frac_right = sps.csr_matrix(
        (data, (row, col)), (face_id.size, g.cell_faces.shape[1])
    )

    assert g.cell_faces.getformat() == "csr"

    pp.matrix_operations.merge_matrices(
        g.cell_faces, cell_frac_right, face_id, matrix_format="csr"
    )

    pp.matrix_operations.stack_mat(g.cell_faces, cell_frac_left)
    g.cell_faces = g.cell_faces.tocsc()

    return 0


def remove_faces(g, face_id, rem_cell_faces=True):
    keep = np.array([True] * g.num_faces)
    keep[face_id] = False
    g.face_nodes = g.face_nodes[:, keep]
    g.num_faces -= face_id.size
    g.face_normals = g.face_normals[:, keep]
    g.face_areas = g.face_areas[keep]
    g.face_centers = g.face_centers[:, keep]
    for key in tags.standard_face_tags():
        g.tags[key] = g.tags[key][keep]

    if rem_cell_faces:
        g.cell_faces = g.cell_faces[keep, :]


def duplicate_nodes(g, nodes, offset):
    cell_node = g.cell_nodes().tocsr()
    face_node = g.face_nodes.tocsc()
    cell_face = g.cell_faces

    num_nodes_to_duplicate = nodes.size

    cell_clusters = [
        np.unique(pp.matrix_operations.slice_indices(cell_node, n)) for n in nodes
    ]

    sz_cell_clusters = [c.size for c in cell_clusters]
    tot_sz = np.sum([sz_cell_clusters])

    rows_cell_map = np.hstack(cell_clusters)
    cell_map = sps.coo_matrix(
        (np.ones(tot_sz), (rows_cell_map, np.arange(tot_sz))),
        shape=(g.num_cells, tot_sz),
    ).tocsc()

    cf_loc = cell_face * cell_map
    c2c = cf_loc.T * cf_loc
    c2c.data = np.clip(np.abs(c2c.data), 0, 1)

    c2c = sps.triu(c2c)


    row_c2c, col_c2c, dat_c2c = sps.find(c2c)

    sort_ind = np.argsort(col_c2c)
    sorted_rows = row_c2c[sort_ind]
    sorted_cols = col_c2c[sort_ind]
    sorted_data = dat_c2c[sort_ind]

    remove_ind = np.zeros(sorted_rows.size, dtype=bool)

    block_start = np.hstack((0, np.cumsum([sz_cell_clusters])))

    col_group_start: int = 0

    for bi in range(num_nodes_to_duplicate):
        col_group_end: int = col_group_start + np.argmax(
            sorted_cols[col_group_start:] == block_start[bi + 1]
        )
        if bi == num_nodes_to_duplicate - 1:
            col_group_end = sorted_cols.size

        block_inds = slice(col_group_start, col_group_end)

        outside = np.logical_or(
            sorted_rows[block_inds] < block_start[bi],
            sorted_rows[block_inds] >= block_start[bi + 1],
        )
        remove_ind[block_inds][outside] = 1

        col_group_start = col_group_end

    sorted_data[remove_ind] = 0

    c2c_loc = sps.coo_matrix((sorted_data, (sorted_rows, sorted_cols)), shape=c2c.shape)
    c2c_loc.eliminate_zeros()

    graph = nx.Graph(c2c_loc)
    subclusters = [sorted(list(c)) for c in nx.connected_components(graph)]

    node_of_subcluster = []
    search_start = 0
    for comp in subclusters:
        ind = search_start + np.argmax(block_start[search_start:] > comp[0]) - 1
        node_of_subcluster.append(ind)
        search_start = ind

    node_of_component = np.array(node_of_subcluster)


    old_node_ind = face_node.indices.copy()
    new_node_ind = face_node.indices.copy()


    node_occ = np.zeros(num_nodes_to_duplicate, dtype=int)

    for ni, comp in zip(node_of_component, subclusters):

        if node_occ[ni] == 0:
            node_occ[ni] += 1
            continue

        loc_cells = rows_cell_map[comp]
        loc_faces = np.unique(
            pp.matrix_operations.slice_indices(g.cell_faces, loc_cells)
        )
        loc_nodes, data_ind = pp.matrix_operations.slice_indices(
            face_node, loc_faces, return_array_ind=True
        )
        incr_ind = data_ind[loc_nodes == nodes[ni]]
        new_node_ind[incr_ind] += node_occ[ni]
        node_occ[ni] += 1

    repetitions = np.ones(g.num_nodes, dtype=np.int32)
    repetitions[nodes] = np.bincount(node_of_component)
    added = repetitions - 1
    num_added = added.sum()

    increment = np.cumsum(np.hstack((0, added)))

    face_node.indices = (new_node_ind + increment[old_node_ind]).astype(np.int32)
    face_node.indptr = face_node.indptr.astype(np.int32)

    face_node._shape = (g.num_nodes + num_added, g.num_faces)

    new_2_old_nodes = pp.matrix_operations.rldecode(
        np.arange(repetitions.size), repetitions
    )
    g.nodes = g.nodes[:, new_2_old_nodes]
    g.global_point_ind = g.global_point_ind[new_2_old_nodes]

    keys = ["node_is_fracture_tip", "node_is_tip_of_some_fracture"]
    for key in keys:
        if hasattr(g, "tags") and key in g.tags:
            g.tags[key] = g.tags[key][new_2_old_nodes].astype(bool)

    return num_added


