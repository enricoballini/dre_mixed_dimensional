from __future__ import annotations

import logging

import numpy as np

import porepy as pp

logger = logging.getLogger(__name__)






def linefractures_to_pts_edges(
    fractures: list[pp.LineFracture], tol: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    pts_list: list[np.ndarray] = []
    edges_list: list[np.ndarray] = []

    for frac in fractures:
        pt_indices: list[int] = []
        for point in frac.points():
            compare_points = [
                np.allclose(point.squeeze(), x, atol=tol) for x in pts_list
            ]
            if not any(compare_points):
                pts_list.append(point.squeeze())
                pt_indices.append(len(pts_list) - 1)
            else:
                pt_indices.append(compare_points.index(True))
        assert len(pt_indices) == 2
        edges_list.append(np.concatenate([np.array(pt_indices), frac.tags]))

    if pts_list:
        pts = np.stack(pts_list, axis=-1)
    else:
        pts = np.zeros([2, 0])
    max_edge_dim = max((np.shape(edge)[0] for edge in edges_list), default=2)
    edges = np.full((max_edge_dim, len(fractures)), -1, dtype=np.int8)
    for row_index, edge in enumerate(edges_list):
        edges[: edge.shape[0], row_index] = edge

    return pts, edges


