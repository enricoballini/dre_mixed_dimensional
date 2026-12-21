from __future__ import annotations

from typing import Optional

import numpy as np

import porepy as pp


def lines_by_polygon(
    poly_pts: np.ndarray, pts: np.ndarray, edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import shapely.geometry as shapely_geometry
    import shapely.speedups as shapely_speedups

    try:
        shapely_speedups.enable()
    except AttributeError:
        pass
    int_pts = np.empty((2, 0))
    poly = shapely_geometry.Polygon(poly_pts[:2, :].T)

    edges_kept_aslist = []

    for ei, e in enumerate(edges.T):
        line = shapely_geometry.LineString([pts[:2, e[0]], pts[:2, e[1]]])
        int_lines = poly.intersection(line)
        if (
            isinstance(int_lines, shapely_geometry.LineString)
            and len(int_lines.coords) > 0
        ):
            if not int_lines.touches(poly) and int_lines.length > 0:
                int_pts = np.c_[int_pts, np.array(int_lines.xy)]
                edges_kept_aslist.append(ei)
        elif type(int_lines) is shapely_geometry.MultiLineString:

            import shapely

            if shapely.__version__[0] > "1":
                lines_for_iteration = [line for line in int_lines.geoms]
            else:
                lines_for_iteration = [line for line in int_lines]

            for int_line in lines_for_iteration:
                if not int_line.touches(poly) and int_line.length > 0:
                    int_pts = np.c_[int_pts, np.array(int_line.xy)]
                    edges_kept_aslist.append(ei)

    int_edges = np.arange(int_pts.shape[1]).reshape((2, -1), order="F")

    if len(edges_kept_aslist) > 0:
        edges_kept_asarray = np.array(edges_kept_aslist)
        edges_kept_asarray.sort()
        int_edges = np.vstack((int_edges, edges[2:, edges_kept_asarray]))
        edges_kept = np.array(edges_kept_asarray, dtype=int)
    else:
        int_edges = np.empty((edges.shape[0], 0), dtype=int)
        edges_kept = np.array(edges_kept_aslist, dtype=int)

    return int_pts, int_edges, edges_kept




def snap_points_to_segments(
    p_edges: np.ndarray,
    edges: np.ndarray,
    tol: float,
    p_to_snap: Optional[np.ndarray] = None,
) -> np.ndarray:

    if p_to_snap is None:
        p_to_snap = p_edges
        mod_edges = True
    else:
        mod_edges = False

    pn = p_to_snap.copy()

    nl = edges.shape[1]
    for ei in range(nl):

        if mod_edges:
            p_start = pn[:, edges[0, ei]].reshape((-1, 1))
            p_end = pn[:, edges[1, ei]].reshape((-1, 1))
        else:
            p_start = p_edges[:, edges[0, ei]].reshape((-1, 1))
            p_end = p_edges[:, edges[1, ei]].reshape((-1, 1))
        d_segment, cp = pp.distances.points_segments(pn, p_start, p_end)
        hit = np.argwhere(d_segment[:, 0] < tol)
        for i in hit:
            if mod_edges and (i == edges[0, ei] or i == edges[1, ei]):
                continue
            pn[:, i] = cp[i, 0, :].reshape((-1, 1))
    return pn
