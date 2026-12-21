from __future__ import annotations

from typing import Optional, Union

import numpy as np

import porepy as pp

from .gmsh_interface import PhysicalNames




def create_2d_grids(
    pts: np.ndarray,
    cells: dict[str, np.ndarray],
    phys_names: dict[str, str],
    cell_info: dict,
    is_embedded: bool = False,
    surface_tag: Optional[str] = None,
    constraints: Optional[np.ndarray] = None,
) -> list[pp.Grid]:
    if surface_tag is None:
        surface_tag = PhysicalNames.FRACTURE.value

    if constraints is None:
        constraints = np.array([], dtype=int)

    if is_embedded:
        g_list: list[pp.Grid] = []

        if "triangle" not in cells:
            return g_list
        tri_cells = cells["triangle"]

        tri_tags = cell_info["triangle"]

        for pn_ind in np.unique(tri_tags):

            pn = phys_names[pn_ind]
            offset = pn.rfind("_")
            frac_num = int(pn[offset + 1 :])
            plane_type = pn[:offset]

            if plane_type != surface_tag[:-1] or int(pn[offset + 1 :]) in constraints:
                continue

            loc_cells = np.where(tri_tags == pn_ind)[0]
            loc_tri_cells = tri_cells[loc_cells, :].astype(int)

            pind_loc, p_map = np.unique(loc_tri_cells, return_inverse=True)
            loc_tri_ind = p_map.reshape((-1, 3))
            g = pp.TriangleGrid(pts[pind_loc, :].transpose(), loc_tri_ind.transpose())
            g.global_point_ind = pind_loc

            g.frac_num = frac_num

            g_list.append(g)

        return g_list

    else:

        triangles = cells["triangle"].transpose()
        g_2d: pp.Grid = pp.TriangleGrid(pts.transpose(), triangles)

        faces = np.reshape(g_2d.face_nodes.indices, (2, -1), order="F")
        faces = np.sort(faces, axis=0)

        idxf = np.lexsort(faces)

        line = np.sort(cells["line"].T, axis=0)
        idxl = np.lexsort(line)
        IC = np.empty(line.shape[1], dtype=int)
        IC[idxl] = np.arange(line.shape[1])

        tmp = np.char.add(faces[0, idxf].astype(str), ",")
        facestr = np.char.add(tmp, faces[1, idxf].astype(str))
        tmp = np.char.add(line[0, idxl].astype(str), ",")
        linestr = np.char.add(tmp, line[1, idxl].astype(str))

        is_line = np.isin(facestr, linestr, assume_unique=True)

        line2face = idxf[is_line][IC]
        if not np.allclose(faces[:, line2face], line):
            raise RuntimeError(
                "Could not find mapping from gmsh lines to pp.Grid faces"
            )

        for tag in np.unique(cell_info["line"]):
            tag_name = phys_names[tag].lower() + "_faces"
            g_2d.tags[tag_name] = np.zeros(g_2d.num_faces, dtype=bool)
            faces = line2face[cell_info["line"] == tag]
            g_2d.tags[tag_name][faces] = True

        g_2d.global_point_ind = np.arange(pts.shape[0])

        return [g_2d]


def create_1d_grids(
    pts: np.ndarray,
    cells: dict[str, np.ndarray],
    phys_names: dict,
    cell_info: dict,
    line_tag: Optional[str] = None,
    tol: float = 1e-4,
    constraints: Optional[np.ndarray] = None,
    return_fracture_tips: bool = True,
) -> Union[list[pp.Grid], tuple[list[pp.Grid], np.ndarray]]:
    if line_tag is None:
        line_tag = PhysicalNames.FRACTURE_INTERSECTION_LINE.value

    if constraints is None:
        constraints = np.empty(0, dtype=int)

    g_1d: list[pp.Grid] = []

    if "line" not in cells:
        return g_1d, np.empty(0)

    line_tags = cell_info["line"]
    line_cells = cells["line"]

    gmsh_tip_num = []
    tip_pts = np.empty(0)

    for i, pn_ind in enumerate(np.unique(line_tags)):
        pn = phys_names[pn_ind]
        offset_index = pn.rfind("_")
        loc_line_cell_num = np.where(line_tags == pn_ind)[0]
        loc_line_pts = line_cells[loc_line_cell_num, :]

        assert loc_line_pts.size > 1

        line_type = pn[:offset_index]

        try:
            frac_num = int(pn[offset_index + 1 :])
        except ValueError:
            frac_num = -1

        if frac_num in constraints:
            continue

        if line_type == PhysicalNames.FRACTURE_TIP.value[:-1]:
            gmsh_tip_num.append(i)

            tip_pts = np.append(tip_pts, np.unique(loc_line_pts))

        elif line_type == line_tag[:-1]:
            loc_pts_1d = np.unique(loc_line_pts)
            loc_coord = pts[loc_pts_1d, :].transpose()
            g = create_embedded_line_grid(loc_coord, loc_pts_1d, tol=tol)
            g.frac_num = int(frac_num)
            g_1d.append(g)

        else:
            pass

    if return_fracture_tips:
        return g_1d, tip_pts
    else:
        return g_1d


def create_0d_grids(
    pts: np.ndarray,
    cells: dict[str, np.ndarray],
    phys_names: dict[int, str],
    cell_info: dict[str, np.ndarray],
    target_tag_stem: Optional[str] = None,
) -> list[pp.PointGrid]:
    if target_tag_stem is None:
        target_tag_stem = PhysicalNames.FRACTURE_INTERSECTION_POINT.value

    g_0d = []

    if "vertex" in cells:
        point_cells = cells["vertex"].ravel()

        physical_name_indices = cell_info["vertex"]

        for pi, phys_names_ind in enumerate(physical_name_indices):
            pn = phys_names[phys_names_ind]
            offset_index = pn.rfind("_")

            phys_name_vertex = pn[:offset_index]

            if phys_name_vertex == target_tag_stem[:-1]:
                g = pp.PointGrid(pts[point_cells[pi]])
                g.global_point_ind = np.atleast_1d(np.asarray(point_cells[pi]))

                g._physical_name_index = int(pn[offset_index + 1 :])

                g_0d.append(g)
            else:
                continue
    return g_0d


def create_embedded_line_grid(
    loc_coord: np.ndarray, glob_id: np.ndarray, tol: float = 1e-4
) -> pp.Grid:
    loc_center = np.mean(loc_coord, axis=1).reshape((-1, 1))
    (
        sorted_coord,
        rot,
        active_dimension,
        sort_ind,
    ) = pp.map_geometry.project_points_to_line(loc_coord, tol)
    g = pp.TensorGrid(sorted_coord)

    nodes = np.zeros(g.nodes.shape)
    nodes[active_dimension] = g.nodes[0]
    g.nodes = nodes

    irot = rot.transpose()
    g.nodes = irot.dot(g.nodes)
    g.nodes += loc_center

    g.global_point_ind = glob_id[sort_ind]
    return g
