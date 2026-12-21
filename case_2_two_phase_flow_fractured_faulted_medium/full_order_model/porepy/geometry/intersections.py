from __future__ import annotations

import logging
from typing import Optional, Union

import numpy as np

import porepy as pp

logger = logging.getLogger(__name__)


def segments_2d(
    start_1: np.ndarray,
    end_1: np.ndarray,
    start_2: np.ndarray,
    end_2: np.ndarray,
    tol: float = 1e-8,
) -> Optional[np.ndarray]:
    start_1 = np.asarray(start_1).astype(float)
    end_1 = np.asarray(end_1).astype(float)
    start_2 = np.asarray(start_2).astype(float)
    end_2 = np.asarray(end_2).astype(float)

    d_1 = end_1 - start_1
    d_2 = end_2 - start_2

    length_1 = np.sqrt(np.sum(d_1 * d_1))
    length_2 = np.sqrt(np.sum(d_2 * d_2))

    d_s = start_2 - start_1


    discr = d_1[0] * (-d_2[1]) - d_1[1] * (-d_2[0])

    if np.abs(discr) < tol * length_1 * length_2:
        logger.debug("The segments are parallel")
        start_cross_line = d_s[0] * d_1[1] - d_s[1] * d_1[0]
        if np.abs(start_cross_line) < tol * max(length_1, length_2):
            logger.debug("Lines are colinear")

            if np.abs(d_1[0]) > tol * length_1:
                t_start_2 = (start_2[0] - start_1[0]) / d_1[0]
                t_end_2 = (end_2[0] - start_1[0]) / d_1[0]
            elif np.abs(d_1[1]) > tol * length_2:
                t_start_2 = (start_2[1] - start_1[1]) / d_1[1]
                t_end_2 = (end_2[1] - start_1[1]) / d_1[1]
            else:
                logger.error("Found what must be a point-edge")
                raise ValueError("Start and endpoint of line should be different")
            if t_start_2 < 0 and t_end_2 < 0:
                logger.debug("Lines are not overlapping")
                return None
            elif t_start_2 > 1 and t_end_2 > 1:
                logger.debug("Lines are not overlapping")
                return None
            t_min = max(min(t_start_2, t_end_2), 0)
            t_max = min(max(t_start_2, t_end_2), 1)

            if t_max - t_min < tol:
                p_1 = start_1 + d_1 * t_min
                logger.debug("Colinear lines share a single point")
                return p_1.reshape((-1, 1))

            logger.debug("Colinear lines intersect along segment")
            p_1 = start_1 + d_1 * t_min
            p_2 = start_1 + d_1 * t_max
            return np.array([[p_1[0], p_2[0]], [p_1[1], p_2[1]]])

        else:
            logger.debug("Lines are not colinear")
            return None
    else:
        t_1 = (d_s[0] * (-d_2[1]) - d_s[1] * (-d_2[0])) / discr
        t_2 = (d_1[0] * d_s[1] - d_1[1] * d_s[0]) / discr

        isect_1 = start_1 + t_1 * d_1
        isect_2 = start_2 + t_2 * d_2
        assert np.allclose(isect_1, isect_2, tol)

        if t_1 >= -tol and t_1 <= (1 + tol) and t_2 >= -tol and t_2 <= (1 + tol):
            logger.debug("Segment intersection found in one point")
            return np.array([[isect_1[0]], [isect_1[1]]])

        return None


def segments_3d(
    start_1: np.ndarray,
    end_1: np.ndarray,
    start_2: np.ndarray,
    end_2: np.ndarray,
    tol: float = 1e-8,
) -> Optional[np.ndarray]:

    xs_1 = start_1[0]
    ys_1 = start_1[1]
    zs_1 = start_1[2]

    xe_1 = end_1[0]
    ye_1 = end_1[1]
    ze_1 = end_1[2]

    dx_1 = xe_1 - xs_1
    dy_1 = ye_1 - ys_1
    dz_1 = ze_1 - zs_1

    xs_2 = start_2[0]
    ys_2 = start_2[1]
    zs_2 = start_2[2]

    xe_2 = end_2[0]
    ye_2 = end_2[1]
    ze_2 = end_2[2]

    dx_2 = xe_2 - xs_2
    dy_2 = ye_2 - ys_2
    dz_2 = ze_2 - zs_2

    deltas_1 = np.array([dx_1, dy_1, dz_1])
    deltas_2 = np.array([dx_2, dy_2, dz_2])

    mask_1 = np.abs(deltas_1) > tol
    mask_2 = np.abs(deltas_2) > tol

    mask_sum = mask_1 + mask_2

    if mask_sum.sum() > 1:
        if mask_sum[0] and mask_sum[1]:
            in_discr = np.array([0, 1])
            not_in_discr = 2
        elif mask_sum[0] and mask_sum[2]:
            in_discr = np.array([0, 2])
            not_in_discr = 1
        else:
            in_discr = np.array([1, 2])
            not_in_discr = 0
    else:
        in_discr = np.arange(2)
        not_in_discr = 2

    discr = (
        deltas_1[in_discr[0]] * deltas_2[in_discr[1]]
        - deltas_1[in_discr[1]] * deltas_2[in_discr[0]]
    )


    if np.abs(discr) < tol:


        if np.any(mask_1 != mask_2):
            return None

        t = deltas_1[mask_1] / deltas_2[mask_2]

        if t.size == 2 and abs(t[0] - t[1]) > tol:
            return None
        elif t.size == 3 and (abs(t[0] - t[1]) > tol or abs(t[0] - t[2]) > tol):
            return None

        diff_start = start_2 - start_1

        dstart_x_delta_x = diff_start[1] * deltas_1[2] - diff_start[2] * deltas_1[1]
        if np.abs(dstart_x_delta_x) > tol:
            return None
        dstart_x_delta_y = diff_start[2] * deltas_1[0] - diff_start[0] * deltas_1[2]
        if np.abs(dstart_x_delta_y) > tol:
            return None
        dstart_x_delta_z = diff_start[0] * deltas_1[1] - diff_start[1] * deltas_1[0]
        if np.abs(dstart_x_delta_z) > tol:
            return None

        if not np.allclose(start_1[~mask_1], start_2[~mask_1], tol):
            return None


        s_1 = start_1[mask_1][0]
        e_1 = end_1[mask_1][0]
        s_2 = start_2[mask_1][0]
        e_2 = end_2[mask_1][0]

        max_1 = max(s_1, e_1)
        min_1 = min(s_1, e_1)
        max_2 = max(s_2, e_2)
        min_2 = min(s_2, e_2)

        if max_1 < min_2:
            return None
        elif max_2 < min_1:
            return None

        lines = np.array([s_1, e_1, s_2, e_2])
        sort_ind = np.argsort(lines)

        target = sort_ind[1:3]

        lines_full = np.vstack((start_1, end_1, start_2, end_2)).transpose()
        return lines_full[:, target]

    else:

        discr = deltas_1[in_discr[0]] * (-deltas_2[in_discr[1]]) - deltas_1[
            in_discr[1]
        ] * (-deltas_2[in_discr[0]])
        t_1 = (
            (start_2[in_discr[0]] - start_1[in_discr[0]]) * (-deltas_2[in_discr[1]])
            - (start_2[in_discr[1]] - start_1[in_discr[1]]) * (-deltas_2[in_discr[0]])
        ) / discr

        t_2 = (
            deltas_1[in_discr[0]] * (start_2[in_discr[1]] - start_1[in_discr[1]])
            - deltas_1[in_discr[1]] * (start_2[in_discr[0]] - start_1[in_discr[0]])
        ) / discr

        if t_1 < 0 or t_1 > 1 or t_2 < 0 or t_2 > 1:
            return None

        z_1_isect = start_1[not_in_discr] + t_1 * deltas_1[not_in_discr]
        z_2_isect = start_2[not_in_discr] + t_2 * deltas_2[not_in_discr]

        if np.abs(z_1_isect - z_2_isect) < tol:
            vec = np.zeros(3)
            vec[in_discr] = start_1[in_discr] + t_1 * deltas_1[in_discr]
            vec[not_in_discr] = z_1_isect
            return vec.reshape((-1, 1))
        else:
            return None










def triangulations(
    p_1: np.ndarray, p_2: np.ndarray, t_1: np.ndarray, t_2: np.ndarray
) -> list[tuple[int, int, float]]:

    import shapely.geometry as shapely_geometry
    import shapely.speedups as shapely_speedups

    try:
        shapely_speedups.enable()
    except AttributeError:
        pass

    n_1 = t_1.shape[1]
    n_2 = t_2.shape[1]
    t_1 = t_1.T
    t_2 = t_2.T

    x_1 = p_1[0, t_1]
    y_1 = p_1[1, t_1]
    x_2 = p_2[0, t_2]
    y_2 = p_2[1, t_2]

    intersections: list[tuple[int, int, float]] = []

    min_x_1 = np.min(x_1, axis=1)
    max_x_1 = np.max(x_1, axis=1)
    min_y_1 = np.min(y_1, axis=1)
    max_y_1 = np.max(y_1, axis=1)

    min_x_2 = np.min(x_2, axis=1)
    max_x_2 = np.max(x_2, axis=1)
    min_y_2 = np.min(y_2, axis=1)
    max_y_2 = np.max(y_2, axis=1)

    poly_2 = [
        shapely_geometry.Polygon(
            [(x_2[j, 0], y_2[j, 0]), (x_2[j, 1], y_2[j, 1]), (x_2[j, 2], y_2[j, 2])]
        )
        for j in range(n_2)
    ]

    for i in range(n_1):
        poly_1 = shapely_geometry.Polygon(
            [(x_1[i, 0], y_1[i, 0]), (x_1[i, 1], y_1[i, 1]), (x_1[i, 2], y_1[i, 2])]
        )
        right = np.squeeze(np.where(min_x_2 > max_x_1[i]))
        left = np.squeeze(np.where(max_x_2 < min_x_1[i]))
        above = np.squeeze(np.where(min_y_2 > max_y_1[i]))
        below = np.squeeze(np.where(max_y_2 < min_y_1[i]))

        outside = np.unique(np.hstack((right, left, above, below)))
        candidates = np.setdiff1d(np.arange(n_2), outside, assume_unique=True)

        for j in candidates:
            isect = poly_1.intersection(poly_2[j])
            if isinstance(isect, shapely_geometry.Polygon):
                intersections.append((i, j, isect.area))
    return intersections


def line_tessellation(
    p1: np.ndarray, p2: np.ndarray, l1: np.ndarray, l2: np.ndarray
) -> list[tuple[int, int, float]]:
    intersections: list[tuple[int, int, float]] = []
    for i in range(l1.shape[1]):
        start_1 = p1[:, l1[0, i]]
        end_1 = p1[:, l1[1, i]]
        for j in range(l2.shape[1]):
            start_2 = p2[:, l2[0, j]]
            end_2 = p2[:, l2[1, j]]
            X = segments_3d(start_1, end_1, start_2, end_2)
            if X is None:
                continue
            elif X.shape[1] == 1:
                intersections.append((i, j, 0.0))
            elif X.shape[1] == 2:
                intersections.append((i, j, np.sqrt(np.sum((X[:, 0] - X[:, 1]) ** 2))))
            else:
                raise AssertionError()

    return intersections




def split_intersecting_segments_2d(
    p: np.ndarray, e: np.ndarray, tol: float = 1e-8, return_argsort: bool = False
) -> Union[
    tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray], np.ndarray],
    tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]],
]:
    if p.dtype == int:
        p = p.astype(float)

    x_min, x_max, y_min, y_max = _axis_aligned_bounding_box_2d(p, e)

    for (cmin, cmax) in [(x_min, x_max), (y_min, y_max)]:
        hit = cmax - cmin < tol
        cmin[hit] -= 0.5 * tol
        cmax[hit] += 0.5 * tol

    pairs = _identify_overlapping_rectangles(x_min, x_max, y_min, y_max)

    start_inds = np.unique(pairs[0])

    num_lines = e.shape[1]

    isect_pt = np.empty(num_lines, dtype=object)
    for i in range(isect_pt.size):
        isect_pt[i] = np.empty(0, dtype=int)

    new_pts = []
    new_ind = p.shape[1]

    for _, line_ind in enumerate(start_inds):
        main = line_ind
        hit = np.where(pairs[0] == main)
        other = np.sort(pairs[1, hit][0])


        def pt(p: np.ndarray, ind: np.ndarray) -> np.ndarray:
            a = p[:, ind]
            if ind.size == 1:
                return a.reshape((-1, 1))
            else:
                return a

        start_main = pt(p, e[0, main])
        end_main = pt(p, e[1, main])
        start_other = pt(p, e[0, other])
        end_other = pt(p, e[1, other])

        def normalize(v):
            nrm = np.sqrt(np.sum(v**2, axis=0))

            hit = nrm < tol
            nrm[hit] = 1
            return v / nrm

        def dist(a, b):
            return np.sqrt(np.sum((a - b) ** 2))

        main_vec = normalize(end_main - start_main)
        if dist(start_other, start_main) > tol:
            main_other_start = normalize(start_other - start_main)
        else:
            main_other_start = normalize(0.5 * (start_other + end_other) - start_main)
        if dist(end_other, start_main) > tol:
            main_other_end = normalize(end_other - start_main)
        else:
            main_other_end = normalize(0.3 * start_other + 0.7 * end_other - start_main)

        def mod_sign(v, tol):
            sgn = np.sign(v)
            sgn[np.abs(v) < tol] = 0
            return sgn

        start_cross = mod_sign(
            main_vec[0] * main_other_start[1] - main_vec[1] * main_other_start[0], tol
        )
        end_cross = mod_sign(
            main_vec[0] * main_other_end[1] - main_vec[1] * main_other_end[0], tol
        )

        relevant = np.where(
            np.logical_or(
                (start_cross * end_cross < 1),
                np.any(np.isnan(main_other_start + main_other_end), axis=0),
            )
        )[0]

        for ri in relevant:
            ipt = segments_2d(
                start_main, end_main, pt(start_other, ri), pt(end_other, ri), tol
            )
            if ipt is not None:
                num_isect = ipt.shape[1]
                isect_pt[main] = np.append(
                    isect_pt[main], new_ind + np.arange(num_isect)
                )
                isect_pt[other[ri]] = np.append(
                    isect_pt[other[ri]], new_ind + np.arange(num_isect)
                )
                new_ind += num_isect

                if num_isect == 1:
                    new_pts.append(ipt.squeeze())
                else:
                    new_pts.append(ipt.squeeze().T)

    if len(new_pts) == 0:
        tags = e[2:].copy()
        mapping = np.arange(e.shape[1])
        tag_info = (tags, mapping)
        if return_argsort:
            return p, e, tag_info, np.arange(e.shape[1])
        else:
            return p, e, tag_info

    else:
        all_pt = np.hstack((p, np.vstack([i for i in new_pts]).T))

        unique_all_pt, ia, ib = pp.utils.setmembership.uniquify_point_set(all_pt, tol)

        new_edge = np.empty((e.shape[0], 0), dtype=int)
        argsort: np.ndarray = np.empty(0, dtype=int)

        for ei in range(num_lines):
            inds = np.unique(ib[np.hstack((e[:2, ei], isect_pt[ei]))])
            num_branches = inds.size - 1
            loc_pts = pt(unique_all_pt, inds)
            loc_start = pt(unique_all_pt, ib[e[0, ei]])
            dist = np.sum((loc_pts - loc_start) ** 2, axis=0)
            assert isinstance(dist, np.ndarray)
            order = np.argsort(dist)
            new_inds = inds[order]
            loc_tags = e[2:, ei].reshape((-1, 1)) * np.ones(num_branches, dtype=int)
            loc_edge = np.vstack((new_inds[:-1], new_inds[1:], loc_tags))

            new_edge = np.hstack((new_edge, loc_edge))
            argsort = np.hstack((argsort, [ei] * loc_edge.shape[1]))

        new_edge[:2] = np.sort(new_edge[:2], axis=0)

        tags = new_edge[2:].copy().ravel()
        _, edge_map, all_2_unique = pp.utils.setmembership.unique_columns_tol(
            new_edge[:2].astype(int), tol
        )
        tag_info = (tags, all_2_unique)

        new_edge = new_edge[:, edge_map]
        argsort = argsort[edge_map]

        if return_argsort:
            return unique_all_pt, new_edge.astype(int), tag_info, argsort
        else:
            return unique_all_pt, new_edge.astype(int), tag_info


def _axis_aligned_bounding_box_2d(
    p: np.ndarray, e: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = p[0]
    y = p[1]

    x_0 = x[e[0]]
    x_1 = x[e[1]]
    y_0 = y[e[0]]
    y_1 = y[e[1]]

    x_min = np.minimum(x_0, x_1)
    x_max = np.maximum(x_0, x_1)
    y_min = np.minimum(y_0, y_1)
    y_max = np.maximum(y_0, y_1)

    return x_min, x_max, y_min, y_max






def _identify_overlapping_rectangles(
    xmin: np.ndarray,
    xmax: np.ndarray,
    ymin: np.ndarray,
    ymax: np.ndarray,
    tol: float = 1e-8,
) -> np.ndarray:
    if xmin.size < 2:
        return np.empty((2, 0))

    sort_ind_min = np.argsort(xmin)
    sort_ind_max = np.argsort(xmax)

    next_min = 0
    next_max = 0

    pairs = []
    active: list = []

    num_lines = xmax.size

    while True:
        if (
            next_min < num_lines
            and xmin[sort_ind_min[next_min]] <= xmax[sort_ind_max[next_max]]
        ):
            between = np.where(
                np.logical_and(
                    ymax[sort_ind_min[next_min]] >= ymin[active],
                    ymin[sort_ind_min[next_min]] <= ymax[active],
                )
            )[0]
            for a in between:
                pairs.append([active[a], sort_ind_min[next_min]])
            active.append(sort_ind_min[next_min])
            next_min += 1
        else:
            active.remove(sort_ind_max[next_max])
            next_max += 1
            if next_max == num_lines:
                break

    if len(pairs) == 0:
        return np.empty((2, 0))
    else:
        final_pairs = np.asarray(pairs).T
        final_pairs.sort(axis=0)
        sort_ind = np.argsort(final_pairs[0])
        final_pairs = final_pairs[:, sort_ind]
        return final_pairs


