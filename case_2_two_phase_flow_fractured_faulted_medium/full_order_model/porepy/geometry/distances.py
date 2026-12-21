from __future__ import annotations

from typing import Union

import numpy as np







def points_segments(
    p: np.ndarray, start: np.ndarray, end: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if start.size < 4:
        start = start.reshape((-1, 1))
        end = end.reshape((-1, 1))
    if p.size < 4:
        p = p.reshape((-1, 1))

    if p.size > 0:
        num_p = p.shape[1]
    else:
        num_p = 0

    num_l = start.shape[1]
    d = np.zeros((num_p, num_l))

    line = end - start
    lengths = np.sqrt(np.sum(line * line, axis=0))

    nd = p.shape[0]
    cp = np.zeros((num_p, num_l, nd))

    if num_p < num_l:
        for pi in range(num_p):
            v = p[:, pi].reshape((-1, 1)) - start
            proj = np.sum(v * line, axis=0) / lengths**2

            less = np.ma.less_equal(proj, 0)
            d[pi, less] = point_pointset(p[:, pi], start[:, less])
            cp[pi, less, :] = np.swapaxes(start[:, less], 1, 0)
            above = np.ma.greater_equal(proj, 1)
            d[pi, above] = point_pointset(p[:, pi], end[:, above])
            cp[pi, above, :] = np.swapaxes(end[:, above], 1, 0)

            between = np.logical_not(np.logical_or(less, above).data)
            proj_p = start[:, between] + proj[between] * line[:, between]
            d[pi, between] = point_pointset(p[:, pi], proj_p)
            cp[pi, between, :] = np.swapaxes(proj_p, 1, 0)
    else:
        for ei in range(num_l):
            v = p - start[:, ei].reshape((-1, 1))
            proj = np.sum(v * line[:, ei].reshape((-1, 1)), axis=0) / lengths[ei] ** 2

            less = np.ma.less_equal(proj, 0)
            d[less, ei] = point_pointset(start[:, ei], p[:, less])
            cp[less, ei, :] = start[:, ei]
            above = np.ma.greater_equal(proj, 1)
            d[above, ei] = point_pointset(end[:, ei], p[:, above])
            cp[above, ei, :] = end[:, ei]

            between = np.logical_not(np.logical_or(less, above).data)
            proj_p = start[:, ei].reshape((-1, 1)) + proj[between] * line[
                :, ei
            ].reshape((-1, 1))
            for proj_i, bi in enumerate(np.where(between)[0]):
                d[bi, ei] = np.min(point_pointset(proj_p[:, proj_i], p[:, bi]))
                cp[bi, ei, :] = proj_p[:, proj_i]

    return d, cp


def point_pointset(
    p: np.ndarray, pset: np.ndarray, exponent: Union[float, int] = 2
) -> np.ndarray:

    if p.ndim == 1:
        pt = p.reshape((-1, 1))
    else:
        pt = p

    if pset.size == 0:
        return np.zeros(0)
    elif pset.size < 4:
        pset_copy = pset.reshape((-1, 1))
    else:
        pset_copy = pset

    return np.power(
        np.sum(np.power(np.abs(pt - pset_copy), exponent), axis=0), 1 / exponent
    )








def segment_overlap_segment_set(
    start: np.ndarray,
    end: np.ndarray,
    start_set: np.ndarray,
    end_set: np.ndarray,
    return_indices: bool = False,
    tol: float = 1e-5,
) -> Union[bool, tuple[bool, np.ndarray]]:

    start_set = np.atleast_2d(start_set)[:2].reshape((2, -1))
    end_set = np.atleast_2d(end_set)[:2].reshape((2, -1))

    start = start.reshape(-1)[:2]
    end = end.reshape(-1)[:2]
    norm = np.linalg.norm(start - end)

    cross = np.empty((2, start_set.shape[1]))
    for idx, (i, j) in enumerate(zip(start_set.T, end_set.T)):
        cross[0, idx] = np.cross(j - i, end - start) / norm
        cross[1, idx] = np.cross(start - i, j - i) / norm

    test = np.abs(cross) < tol
    overlap = np.logical_and(test[0, :], test[1, :])

    if return_indices:
        return bool(np.any(overlap)), np.where(overlap)[0]

    return bool(np.any(overlap))
