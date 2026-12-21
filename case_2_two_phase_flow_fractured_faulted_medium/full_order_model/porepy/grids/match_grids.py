import logging
from typing import Optional

import numpy as np
import scipy.sparse as sps
from typing_extensions import Literal

import porepy as pp
from porepy.grids.structured import TensorGrid
from porepy.utils.setmembership import ismember_rows, unique_columns_tol


logger = logging.getLogger(__name__)


def match_1d(
    new_g: pp.Grid,
    old_g: pp.Grid,
    tol: float,
    scaling: Optional[Literal["averaged", "integrated"]] = None,
) -> sps.csr_matrix:
    cell_nodes_new = new_g.cell_nodes()
    cell_nodes_old = old_g.cell_nodes()
    nodes_new = pp.utils.mcolon.mcolon(
        cell_nodes_new.indptr[0:-1], cell_nodes_new.indptr[1:]
    )
    nodes_old = pp.utils.mcolon.mcolon(
        cell_nodes_old.indptr[0:-1], cell_nodes_old.indptr[1:]
    )

    lines_new = cell_nodes_new.indices[nodes_new].reshape((2, -1), order="F")
    lines_old = cell_nodes_old.indices[nodes_old].reshape((2, -1), order="F")

    p_new = new_g.nodes
    p_old = old_g.nodes

    intersect = pp.intersections.line_tessellation(p_new, p_old, lines_new, lines_old)

    num = len(intersect)
    new_g_ind = np.zeros(num, dtype=int)
    old_g_ind = np.zeros(num, dtype=int)
    weights = np.zeros(num)

    for ind, i in enumerate(intersect):
        new_g_ind[ind] = i[0]
        old_g_ind[ind] = i[1]
        weights[ind] = i[2]

    if scaling == "averaged":
        weights /= new_g.cell_volumes[new_g_ind]
    elif scaling == "integrated":
        weights /= old_g.cell_volumes[old_g_ind]
    elif scaling is None:
        mask = weights > tol
        new_g_ind = new_g_ind[mask]
        old_g_ind = old_g_ind[mask]
        weights = np.ones_like(new_g_ind)

    return sps.coo_matrix(
        (weights, (new_g_ind, old_g_ind)), shape=(new_g.num_cells, old_g.num_cells)
    ).tocsr()


def match_2d(
    new_g: pp.Grid,
    old_g: pp.Grid,
    tol: float,
    scaling: Optional[Literal["averaged", "integrated"]] = None,
) -> sps.csr_matrix:

    def proj_pts(p, center, normal):
        rot = pp.map_geometry.project_plane_matrix(p - center, normal)
        return rot.dot(p - center)[:2]

    cn_new = new_g.cell_nodes().tocsc()
    if not np.all(np.diff(cn_new.indptr) == (new_g.dim + 1)):
        raise ValueError(
            "Matching of 2d grids has only been implemented for simplex grids."
        )

    cn_new_array = cn_new.indices.reshape((new_g.dim + 1, new_g.num_cells), order="F")

    cn_old = old_g.cell_nodes().tocsc()
    if not np.all(np.diff(cn_old.indptr) == (new_g.dim + 1)):
        raise ValueError(
            "Matching of 2d grids has only been implemented for simplex grids."
        )

    cn_old_array = cn_old.indices.reshape((old_g.dim + 1, old_g.num_cells), order="F")

    cc = np.mean(new_g.nodes, axis=1).reshape((3, 1))
    n = pp.map_geometry.compute_normal(new_g.nodes - cc)
    n_old = pp.map_geometry.compute_normal(old_g.nodes - cc)
    if not (np.allclose(n, n_old) or np.allclose(n, -n_old)):
        raise ValueError("The new and old grid must lie in the same plane")

    isect = pp.intersections.triangulations(
        proj_pts(new_g.nodes, cc, n),
        proj_pts(old_g.nodes, cc, n),
        cn_new_array,
        cn_old_array,
    )

    num = len(isect)
    new_g_ind = np.zeros(num, dtype=int)
    old_g_ind = np.zeros(num, dtype=int)
    weights = np.zeros(num)

    for ind, i in enumerate(isect):
        new_g_ind[ind] = i[0]
        old_g_ind[ind] = i[1]
        weights[ind] = i[2]

    if scaling == "averaged":
        weights /= new_g.cell_volumes[new_g_ind]
    elif scaling == "integrated":
        weights /= old_g.cell_volumes[old_g_ind]
    elif scaling is None:
        mask = weights > tol
        new_g_ind = new_g_ind[mask]
        old_g_ind = old_g_ind[mask]
        weights = np.ones_like(new_g_ind)

    return sps.coo_matrix(
        (weights, (new_g_ind, old_g_ind)), shape=(new_g.num_cells, old_g.num_cells)
    ).tocsr()


def match_grids_along_1d_mortar(
    mg: pp.MortarGrid,
    g_new: pp.Grid,
    g_old: pp.Grid,
    tol: float,
    scaling: Literal["averaged", "integrated"],
) -> sps.csr_matrix:


    def cells_from_faces(g, fi):
        f, ci, _ = sps.find(g.cell_faces[fi])
        if f.size != fi.size:
            raise ValueError("We assume fi are boundary faces")

        ismem, ind_map = ismember_rows(fi, fi[f], sort=False)
        if not np.all(ismem):
            raise ValueError

        return ci[ind_map]

    def create_1d_from_nodes(nodes):
        if not pp.geometry_property_checks.points_are_collinear(nodes, tol=tol):
            raise ValueError("Nodes are not colinear")

        sort_ind = pp.map_geometry.sort_points_on_line(nodes, tol=tol)
        n = nodes[:, sort_ind]
        unique_nodes, _, _ = unique_columns_tol(n, tol=tol)
        g = TensorGrid(np.arange(unique_nodes.shape[1]))
        g.nodes = unique_nodes
        g.compute_geometry()
        return g, sort_ind

    def nodes_of_faces(g, fi):
        f = np.zeros(g.num_faces)
        f[fi] = 1
        nodes = np.where(g.face_nodes * f > 0)[0]
        return nodes

    def face_to_cell_map(g_2d, g_1d, loc_faces, loc_nodes):
        fn = g_2d.face_nodes.indices.reshape((g_2d.dim, g_2d.num_faces), order="F")
        fn_loc = fn[:, loc_faces]

        ind_map = np.zeros(g_2d.num_faces, dtype=int)
        ind_map[loc_nodes] = np.arange(loc_nodes.size)

        fn_loc = ind_map[fn_loc]

        if loc_faces.size == 1:
            fn_loc = fn_loc.reshape((2, 1))

        cn = g_1d.cell_nodes().indices.reshape((2, g_1d.num_cells), order="F")

        ismem, ind = ismember_rows(fn_loc, cn)

        if not np.all(ismem):
            raise ValueError

        return ind

    _, faces_on_boundary_old, _ = sps.find(mg._primary_to_mortar_int)
    nodes_on_boundary_old = nodes_of_faces(g_old, faces_on_boundary_old)
    nodes_1d_old = g_old.nodes[:, nodes_on_boundary_old]

    normal = g_old.face_normals[:, faces_on_boundary_old[0]].reshape((3, 1))

    g_aux, _ = create_1d_from_nodes(nodes_1d_old)

    start = g_aux.nodes[:, 0]
    end = g_aux.nodes[:, -1]
    mp = 0.5 * (start + end).reshape((3, 1))

    bound_cells_old = cells_from_faces(g_old, faces_on_boundary_old)
    cc_old = g_old.cell_centers[:, bound_cells_old]
    side_old = np.sign(np.sum(((cc_old - mp) * normal), axis=0))

    pos_side_old = np.where(side_old > 0)[0]
    neg_side_old = np.where(side_old < 0)[0]
    if pos_side_old.size + neg_side_old.size != side_old.size:
        raise ValueError

    both_sides_old = [pos_side_old, neg_side_old]

    nodes_new = g_new.nodes

    nodes_1d_new = g_new.nodes[:, nodes_on_boundary_old]
    g_aux_new, _ = create_1d_from_nodes(nodes_1d_new)
    start_new = g_aux_new.nodes[:, 0]
    end_new = g_aux_new.nodes[:, -1]

    dist, _ = pp.distances.points_segments(nodes_new, start_new, end_new)
    hit = np.argwhere(dist.ravel() < tol).reshape((1, -1))[0]


    fn = g_new.face_nodes.indices.reshape((2, g_new.num_faces), order="F")
    fn_in_hit = np.isin(fn, hit)
    faces_by_hit = np.where(np.all(fn_in_hit, axis=0))[0]
    faces_on_boundary_new = np.where(g_new.tags["fracture_faces"].ravel())[0]
    faces_on_boundary_new = np.intersect1d(faces_by_hit, faces_on_boundary_new)

    bound_cells_new = cells_from_faces(g_new, faces_on_boundary_new)
    cc_new = g_new.cell_centers[:, bound_cells_new]
    side_new = np.sign(np.sum(((cc_new - mp) * normal), axis=0))

    pos_side_new = np.where(side_new > 0)[0]
    neg_side_new = np.where(side_new < 0)[0]
    if pos_side_new.size + neg_side_new.size != side_new.size:
        raise ValueError

    both_sides_new = [pos_side_new, neg_side_new]

    matrix = sps.coo_matrix((g_old.num_faces, g_new.num_faces))

    for so, sn in zip(both_sides_old, both_sides_new):
        if len(sn) == 0 or len(so) == 0:
            continue

        loc_faces_old = faces_on_boundary_old[so]
        loc_nodes_old = np.unique(nodes_of_faces(g_old, loc_faces_old))
        g_aux_old, sort_ind_old = create_1d_from_nodes(g_old.nodes[:, loc_nodes_old])

        loc_faces_new = faces_on_boundary_new[sn]
        loc_nodes_new = np.unique(fn[:, loc_faces_new])
        g_aux_new, sort_ind_new = create_1d_from_nodes(nodes_new[:, loc_nodes_new])

        n_loc_old = loc_faces_old.size
        face_map_old = sps.coo_matrix(
            (np.ones(n_loc_old), (np.arange(n_loc_old), loc_faces_old)),
            shape=(n_loc_old, g_old.num_faces),
        )

        n_loc_new = loc_faces_new.size
        face_map_new = sps.coo_matrix(
            (np.ones(n_loc_new), (np.arange(n_loc_new), loc_faces_new)),
            shape=(n_loc_new, g_new.num_faces),
        )


        rows = face_to_cell_map(
            g_old, g_aux_old, loc_faces_old, loc_nodes_old[sort_ind_old]
        )
        cols = np.arange(rows.size)
        face_to_cell_old = sps.coo_matrix((np.ones(rows.size), (rows, cols)))

        between_cells = match_1d(g_aux_old, g_aux_new, tol, scaling)


        rows = face_to_cell_map(
            g_new, g_aux_new, loc_faces_new, loc_nodes_new[sort_ind_new]
        )
        cols = np.arange(rows.size)
        face_to_cell_new = sps.coo_matrix((np.ones(rows.size), (rows, cols)))

        face_map_segment = face_to_cell_old.T * between_cells * face_to_cell_new

        face_map = face_map_old.T * face_map_segment * face_map_new

        matrix += face_map


    return matrix.tocsr()




