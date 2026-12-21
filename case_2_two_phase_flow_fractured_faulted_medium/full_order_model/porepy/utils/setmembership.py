from __future__ import annotations

from typing import Any, Tuple

import numba
import numpy as np
from scipy.spatial import KDTree


def unique_rows(
    data: np.ndarray[Any, np.dtype[np.float64]]
) -> Tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.int64]],
    np.ndarray[Any, np.dtype[np.int64]],
]:
    b = np.ascontiguousarray(data).view(
        np.dtype((np.void, data.dtype.itemsize * data.shape[1]))
    )
    _, ia = np.unique(b, return_index=True)
    _, ic = np.unique(b, return_inverse=True)
    return data[ia], ia, ic


def ismember_rows(
    a: np.ndarray[Any, np.dtype[np.int64]],
    b: np.ndarray[Any, np.dtype[np.int64]],
    sort: float = True,
) -> Tuple[np.ndarray[Any, np.dtype[np.bool_]], np.ndarray[Any, np.dtype[np.int64]]]:

    if sort and a.ndim > 1:
        sa = np.sort(a, axis=0)
        sb = np.sort(b, axis=0)
    else:
        sa = a
        sb = b

    b = np.atleast_1d(b)
    a = np.atleast_1d(a)
    num_a = a.shape[-1]

    c = np.hstack((sa, sb))
    if a.ndim > 1:
        _, ind = np.unique(c, axis=1, return_inverse=True)
    else:
        _, ind = np.unique(c, return_inverse=True)

    ind_a = ind[:num_a]
    ind_b = ind[num_a:]

    ismem_a = np.isin(ind_a, ind_b)

    sort_ind = np.argsort(ind_b)
    ypos = np.searchsorted(ind_b[sort_ind], ind_a[ismem_a])
    ia = sort_ind[ypos]

    return ismem_a, ia


def unique_columns_tol(
    mat: np.ndarray,
    tol: float = 1e-8,
) -> Tuple[
    np.ndarray,
    np.ndarray[Any, np.dtype[np.int64]],
    np.ndarray[Any, np.dtype[np.int64]],
]:
    mat = np.atleast_2d(mat)

    if mat.shape[1] == 0:
        return mat, np.array([], dtype=int), np.array([], dtype=int)
    elif mat.shape[1] == 1:
        return mat, np.array([0], dtype=int), np.array([0], dtype=int)

    if issubclass(mat.dtype.type, np.int_) and tol < 0.5:
        un_ar, new_2_old, old_2_new = np.unique(
            mat, return_index=True, return_inverse=True, axis=1
        )
        return un_ar, new_2_old, old_2_new

    @numba.jit("Tuple((b1[:],i8[:],i8[:]))(f8[:, :],f8)", nopython=True, cache=True)
    def _numba_distance(mat, tol):
        num_cols = mat.shape[0]
        keep = np.zeros(num_cols, dtype=numba.types.bool_)
        keep[0] = True
        keep_counter = 1

        old_2_new = np.arange(num_cols)

        for i in range(1, num_cols):
            d = np.sum((mat[i] - mat[keep]) ** 2, axis=1)
            condition = d < tol**2

            if np.any(condition):
                old_2_new[i] = np.argmin(d)
            else:
                keep[i] = True
                old_2_new[i] = keep_counter
                keep_counter += 1

        new_2_old = np.nonzero(keep)[0]

        return keep, new_2_old, old_2_new

    mat_t = np.atleast_2d(mat.T).astype(float)

    keep, new_2_old, old_2_new = _numba_distance(mat_t, tol)

    return mat[:, keep], new_2_old, old_2_new


def uniquify_point_set(
    points: np.ndarray[Any, np.dtype[np.float64]], tol: float = 1e-8
) -> Tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.int64]],
    np.ndarray[Any, np.dtype[np.int64]],
]:
    num_p = points.shape[1]
    tree = KDTree(points.T)

    pairs = tree.query_pairs(tol, output_type="ndarray")

    if pairs.size == 0:
        return points, np.arange(num_p), np.arange(num_p)


    pair_arr = np.sort(pairs, axis=1)
    sorted_arr = pair_arr[np.lexsort((pair_arr[:, 1], pair_arr[:, 0]))].T

    duplicate = np.isin(sorted_arr[0], sorted_arr[1])
    reduced_arr = sorted_arr[:, np.logical_not(duplicate)]

    not_in_pairs = np.setdiff1d(np.arange(points.shape[1]), pair_arr.ravel())
    reduced_arr = np.hstack((reduced_arr, np.tile(not_in_pairs, (2, 1))))

    ia = np.unique(reduced_arr[0])

    ib = np.arange(num_p)
    _, inv_map = np.unique(reduced_arr[0], return_inverse=True)
    ib[reduced_arr[0]] = inv_map
    ib[reduced_arr[1]] = ib[reduced_arr[0]]

    upoints = points[:, ia]

    return upoints, ia, ib
