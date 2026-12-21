import logging
import time
from typing import Any, Dict, Tuple

import meshio
import numpy as np

from . import msh_2_grid
from .gmsh_interface import PhysicalNames


logger = logging.getLogger(__name__)




def triangle_grid_from_gmsh(file_name, constraints=None, **kwargs):
    if constraints is None:
        constraints = np.empty(0, dtype=int)

    start_time = time.time()

    if file_name.endswith(".msh"):
        file_name = file_name[:-4]
    out_file = file_name + ".msh"

    pts, cells, cell_info, phys_names = _read_gmsh_file(out_file)

    logger.info("Create grids of various dimensions")
    g_2d = msh_2_grid.create_2d_grids(
        pts, cells, is_embedded=False, phys_names=phys_names, cell_info=cell_info
    )
    g_1d, _ = msh_2_grid.create_1d_grids(
        pts,
        cells,
        phys_names,
        cell_info,
        line_tag=PhysicalNames.FRACTURE.value,
        constraints=constraints,
        **kwargs,
    )
    g_0d = msh_2_grid.create_0d_grids(pts, cells, phys_names, cell_info)
    grids = [g_2d, g_1d, g_0d]

    logger.info(
        "Grid creation completed. Elapsed time " + str(time.time() - start_time)
    )

    for g_set in grids:
        if len(g_set) > 0:
            s = (
                "Created "
                + str(len(g_set))
                + " "
                + str(g_set[0].dim)
                + "-d grids with "
            )
            num = 0
            for g in g_set:
                num += g.num_cells
            s += str(num) + " cells"
            logger.info(s)

    return grids


def line_grid_from_gmsh(file_name, constraints=None, **kwargs):
    if constraints is None:
        constraints = np.empty(0, dtype=int)

    start_time = time.time()

    if file_name.endswith(".msh"):
        file_name = file_name[:-4]
    out_file = file_name + ".msh"

    pts, cells, cell_info, phys_names = _read_gmsh_file(out_file)

    logger.info("Create grids of various dimensions")
    g_1d, _ = msh_2_grid.create_1d_grids(
        pts,
        cells,
        phys_names,
        cell_info,
        line_tag=PhysicalNames.FRACTURE.value,
        constraints=constraints,
        **kwargs,
    )
    g_0d = msh_2_grid.create_0d_grids(pts, cells, phys_names, cell_info)
    grids = [g_1d, g_0d]

    logger.info(
        "Grid creation completed. Elapsed time " + str(time.time() - start_time)
    )

    for g_set in grids:
        if len(g_set) > 0:
            s = (
                "Created "
                + str(len(g_set))
                + " "
                + str(g_set[0].dim)
                + "-d grids with "
            )
            num = 0
            for g in g_set:
                num += g.num_cells
            s += str(num) + " cells"
            logger.info(s)

    return grids




def _read_gmsh_file(
    file_name: str,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[int, str]]:
    mesh = meshio.read(file_name)

    pts = mesh.points
    cells = mesh.cells
    cell_info = mesh.cell_data
    phys_names = {v[0]: k for k, v in mesh.field_data.items()}

    if isinstance(cells, list):

        tmp_cells: Dict[str, Any] = {}
        tmp_info: Dict[str, Any] = {}
        keys = set([cb.type for cb in cells])
        for key in keys:
            tmp_cells[key] = []
            tmp_info[key] = []

        for cb, info in zip(cells, cell_info["gmsh:physical"]):
            tmp_cells[cb.type].append(cb.data)
            tmp_info[cb.type].append(info)

        for k, v in tmp_cells.items():
            tmp_cells[k] = np.vstack([part for part in v])
        for k, v in tmp_info.items():
            tmp_info[k] = np.hstack([part for part in v])

        cells = tmp_cells
        cell_info = tmp_info
    else:
        for k, v in cell_info.items():
            cell_info[k] = v["gmsh:physical"]

    return pts, cells, cell_info, phys_names
