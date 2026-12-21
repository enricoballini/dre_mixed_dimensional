from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
import scipy.sparse as sps

import porepy as pp
from porepy.fracs import split_grid
from porepy.grids import mortar_grid
from porepy.grids.md_grid import MixedDimensionalGrid
from porepy.utils import mcolon

logger = logging.getLogger(__name__)

mortar_sides = mortar_grid.MortarSides


def subdomains_to_mdg(
    subdomains: list[list[pp.Grid]],
    time_tot: Optional[float] = None,
    **kwargs,
) -> pp.MixedDimensionalGrid:

    check_highest_dim = kwargs.get("check_highest_dim", False)
    _tag_faces(subdomains, check_highest_dim)
    logger.info("Assemble mdg")
    tm_mdg = time.time()

    mdg, sd_pair_to_face_cell_map = _assemble_mdg(subdomains)
    logger.info("Done. Elapsed time " + str(time.time() - tm_mdg))

    logger.info("Compute geometry")
    tm_geom = time.time()
    mdg.compute_geometry()

    logger.info("Done. Elapsed time " + str(time.time() - tm_geom))
    logger.info("Split fractures")
    tm_split = time.time()

    mdg, node_pairs = split_grid.split_fractures(
        mdg, sd_pair_to_face_cell_map, **kwargs
    )
    logger.info("Done. Elapsed time " + str(time.time() - tm_split))

    create_interfaces(mdg, node_pairs)

    if time_tot is not None:
        logger.info(
            "Mesh construction completed. Total time " + str(time.time() - time_tot)
        )

    return mdg


def _tag_faces(grids, check_highest_dim=True):
    if check_highest_dim:
        assert len(grids[0]) == 1, "Must be exactly" "1 grid of dim: " + str(len(grids))

    for g_h in np.atleast_1d(grids[0]):
        bnd_faces = g_h.get_all_boundary_faces()
        domain_boundary_tags = np.zeros(g_h.num_faces, dtype=bool)
        domain_boundary_tags[bnd_faces] = True
        g_h.tags["domain_boundary_faces"] = domain_boundary_tags

        fn_h = g_h.face_nodes[:, bnd_faces].tocsr()

        bnd_nodes, _, _ = sps.find(fn_h)

        bnd_nodes_glb = g_h.global_point_ind[np.unique(bnd_nodes)]


        global_node_as_fracture_tip = np.array([], dtype=int)
        num_occ_nodes = np.array([], dtype=int)

        for g_dim in grids[1:-1]:
            for g in g_dim:
                bnd_faces_l = g.get_all_boundary_faces()
                indptr = g.face_nodes.indptr
                fn_loc = mcolon.mcolon(indptr[bnd_faces_l], indptr[bnd_faces_l + 1])
                nodes_loc = g.face_nodes.indices[fn_loc]
                nodes_glb = g.global_point_ind[nodes_loc]
                node_on_tip_not_global_bnd = np.in1d(
                    nodes_glb, bnd_nodes_glb, invert=True
                )

                n_per_face = _nodes_per_face(g)
                is_tip_face = np.any(
                    node_on_tip_not_global_bnd.reshape(
                        (n_per_face, bnd_faces_l.size), order="F"
                    ),
                    axis=0,
                )

                if g.dim == 2:
                    assert n_per_face == 2
                    not_tip = np.where(np.logical_not(is_tip_face))[0]
                    for fi in not_tip:
                        g1 = fn_h[nodes_glb[2 * fi]].indices
                        g2 = fn_h[nodes_glb[2 * fi + 1]].indices
                        if np.intersect1d(g1, g2).size == 0:
                            is_tip_face[fi] = True

                g.tags["tip_faces"][bnd_faces_l[is_tip_face]] = True
                domain_boundary_tags = np.zeros(g.num_faces, dtype=bool)
                domain_boundary_tags[bnd_faces_l[np.logical_not(is_tip_face)]] = True
                g.tags["domain_boundary_faces"] = domain_boundary_tags

                is_tip_node = np.zeros(g.num_nodes, dtype=bool)
                is_tip_node[nodes_loc[node_on_tip_not_global_bnd]] = True
                g.tags["tip_nodes"] = is_tip_node

                if g.dim == g_h.dim - 1:
                    nodes_on_fracture_tip = np.unique(
                        nodes_glb.reshape((n_per_face, bnd_faces_l.size), order="F")[
                            :, is_tip_face
                        ]
                    )

                    global_node_as_fracture_tip = np.hstack(
                        (global_node_as_fracture_tip, nodes_on_fracture_tip)
                    )
                    num_occ_nodes = np.hstack((num_occ_nodes, g.global_point_ind))

        may_be_tip = np.where(np.bincount(global_node_as_fracture_tip) == 1)[0]
        occurs_once = np.where(np.bincount(num_occ_nodes) == 1)[0]
        true_tip = np.intersect1d(may_be_tip, occurs_once)

        _, local_true_tip = pp.utils.setmembership.ismember_rows(
            true_tip, g_h.global_point_ind
        )
        tip_tag = np.zeros(g_h.num_nodes, dtype=bool)
        tip_tag[local_true_tip] = True
        g_h.tags["node_is_fracture_tip"] = tip_tag

        on_any_tip = np.where(np.bincount(global_node_as_fracture_tip) > 0)[0]
        _, local_any_tip = pp.utils.setmembership.ismember_rows(
            on_any_tip, g_h.global_point_ind
        )
        tip_of_a_fracture = np.zeros_like(tip_tag)
        tip_of_a_fracture[local_any_tip] = True
        g_h.tags["node_is_tip_of_some_fracture"] = tip_of_a_fracture


def _nodes_per_face(g):
    if ("TensorGrid" in g.name or "CartGrid" in g.name) and g.dim == 3:
        n_per_face = 4
    elif "TetrahedralGrid" in g.name:
        n_per_face = 3
    elif ("TensorGrid" in g.name or "CartGrid" in g.name) and g.dim == 2:
        n_per_face = 2
    elif "TriangleGrid" in g.name:
        n_per_face = 2
    elif ("TensorGrid" in g.name or "CartGrid" in g.name) and g.dim == 1:
        n_per_face = 1
    else:
        raise ValueError(
            "Can not find number of nodes per face for grid: " + str(g.name)
        )
    return n_per_face


def _assemble_mdg(
    subdomains, **kwargs
) -> tuple[pp.MixedDimensionalGrid, dict[tuple[pp.Grid, pp.Grid], sps.spmatrix]]:

    mdg = MixedDimensionalGrid()
    for sd_d in subdomains:
        mdg.add_subdomains(sd_d)

    sd_pair_to_face_cell_map: dict[tuple[pp.Grid, pp.Grid], sps.spmatrix] = {}

    for dim in range(len(subdomains) - 1):
        if len(subdomains[dim + 1]) == 0:
            continue

        for hsd in subdomains[dim]:

            n_per_face = _nodes_per_face(hsd)

            fn_loc = hsd.face_nodes.indices.reshape(
                (n_per_face, hsd.num_faces), order="F"
            )
            fn = hsd.global_point_ind[fn_loc]
            fn = np.sort(fn, axis=0)


            if hsd.dim > 1:
                cn = []
                num_cn = [0]
                for lg in subdomains[dim + 1]:
                    cn_loc = lg.cell_nodes().indices.reshape(
                        (n_per_face, lg.num_cells), order="F"
                    )
                    cn.append(np.sort(lg.global_point_ind[cn_loc], axis=0))
                    num_cn.append(lg.num_cells)

                cn_all = np.hstack([c for c in cn])
                cell_node_offsets = np.cumsum(num_cn)
            else:
                cn_all = np.array(
                    [
                        np.atleast_1d(lg.global_point_ind)[0]
                        for lg in subdomains[dim + 1]
                    ]
                )
                cell_node_offsets = np.arange(cn_all.size + 1)
                fn = fn.ravel()

            is_mem, cell_2_face = pp.utils.setmembership.ismember_rows(
                cn_all, fn, sort=False
            )

            if is_mem.size != cell_2_face.size:
                tmp = -np.ones(is_mem.size, dtype=int)
                tmp[is_mem] = cell_2_face
                cell_2_face = tmp

            for counter, lsd in enumerate(subdomains[dim + 1]):
                ind = slice(cell_node_offsets[counter], cell_node_offsets[counter + 1])
                loc_mem = is_mem[ind]
                if np.sum(loc_mem) == 0:
                    continue
                assert np.all(loc_mem)
                face_cell_map = sps.csc_matrix(
                    (
                        np.ones(loc_mem.size, dtype=bool),
                        (np.arange(loc_mem.size), cell_2_face[ind]),
                    ),
                    shape=(lsd.num_cells, hsd.num_faces),
                )
                sd_pair_to_face_cell_map[(hsd, lsd)] = face_cell_map

    return mdg, sd_pair_to_face_cell_map


def create_interfaces(
    mdg: pp.MixedDimensionalGrid,
    sd_pair_to_face_cell_map: dict[tuple[pp.Grid, pp.Grid], sps.spmatrix],
):


    for sd_pair, face_cells in sd_pair_to_face_cell_map.items():

        sd_h, sd_l = sd_pair

        num_sides = np.bincount(face_cells.indices)

        if np.max(num_sides) > 2:
            raise ValueError(
                """Found low-dimensional cell which corresponds to
                             too many high-dimensional faces."""
            )

        if np.all(num_sides > 1):
            side_g = {
                mortar_sides.LEFT_SIDE: sd_l.copy(),
                mortar_sides.RIGHT_SIDE: sd_l.copy(),
            }
        else:
            side_g = {mortar_sides.LEFT_SIDE: sd_l.copy()}
        mg = mortar_grid.MortarGrid(sd_l.dim, side_g, face_cells)

        mdg.add_interface(mg, sd_pair, face_cells)
