from __future__ import annotations

from typing import Optional, Union

import numpy as np
import scipy.sparse as sps
from typing_extensions import Literal

from porepy.utils.mcolon import mcolon




def zero_rows(A: sps.csr_matrix, rows: np.ndarray) -> None:
    if A.getformat() != "csr":
        raise ValueError("Need a csr matrix")
    indptr = A.indptr
    row_indptr = mcolon(indptr[rows], indptr[rows + 1])
    A.data[row_indptr] = 0


def merge_matrices(
    A: sps.spmatrix,
    B: sps.spmatrix,
    lines_to_replace: np.ndarray,
    matrix_format: Literal["csr", "csc"],
) -> None:
    if not all((s == matrix_format for s in (A.getformat(), B.getformat()))):
        raise ValueError(
            f"Both matrices should be of the specified format {matrix_format}"
        )
    if matrix_format == "csr":
        if A.shape[1] != B.shape[1]:
            raise ValueError(
                f"Unequal number of matrix columns: {A.shape[1]} and {B.shape[1]}"
            )
        if lines_to_replace.size != B.shape[0]:
            raise ValueError("B.shape[0] must equal size of lines")
    if matrix_format == "csc":
        if A.shape[0] != B.shape[0]:
            raise ValueError(
                f"Unequal number of matrix columns: {A.shape[0]} and {B.shape[0]}"
            )
        if lines_to_replace.size != B.shape[1]:
            raise ValueError("B.shape[1] must equal size of lines")
    if np.unique(lines_to_replace).size != lines_to_replace.size:
        raise ValueError("Can only merge unique lines")
    indptr = A.indptr
    indices = A.indices
    data = A.data

    ind_ix = mcolon(indptr[lines_to_replace], indptr[lines_to_replace + 1])

    num_rem = np.zeros(indptr.size, dtype=np.int32)
    num_rem[lines_to_replace + 1] = (
        indptr[lines_to_replace + 1] - indptr[lines_to_replace]
    )
    num_rem = np.cumsum(num_rem, dtype=num_rem.dtype)

    indptr = indptr - num_rem

    keep = np.ones(A.data.size, dtype=bool)
    keep[ind_ix] = False
    indices = indices[keep]
    data = data[keep]

    b_indptr = B.indptr
    b_indices = B.indices
    b_data = B.data

    num_added = np.zeros(indptr.size, dtype=np.int32)
    num_added[lines_to_replace + 1] = b_indptr[1:] - b_indptr[:-1]
    num_added = np.cumsum(num_added, dtype=num_added.dtype)

    rep = np.diff(b_indptr)
    indPos = np.repeat(indptr[lines_to_replace], rep)

    A.indices = np.insert(indices, indPos, b_indices)
    A.data = np.insert(data, indPos, b_data)
    A.indptr = indptr + num_added


def stack_mat(A: sps.spmatrix, B: sps.spmatrix):
    if A.getformat() != "csc" and A.getformat() != "csr":
        raise ValueError("Need a csc or csr matrix")
    elif A.getformat() != B.getformat():
        raise ValueError("A and B must be of same matrix type")
    if A.getformat() == "csc":
        if A.shape[0] != B.shape[0]:
            raise ValueError("A.shape[0] must equal B.shape[0]")
    if A.getformat() == "csr":
        if A.shape[1] != B.shape[1]:
            raise ValueError("A.shape[0] must equal B.shape[0]")
    if B.indptr.size == 1:
        return
    A.indptr = np.append(A.indptr, B.indptr[1:] + A.indptr[-1])
    A.indices = np.append(A.indices, B.indices)
    A.data = np.append(A.data, B.data)

    if A.getformat() == "csc":
        A._shape = (A._shape[0], A._shape[1] + B._shape[1])
    if A.getformat() == "csr":
        A._shape = (A._shape[0] + B._shape[0], A._shape[1])


def copy(A: sps.spmatrix) -> sps.spmatrix:
    if A.getformat() == "csc":
        return sps.csc_matrix((A.data, A.indices, A.indptr), shape=A.shape)
    elif A.getformat() == "csr":
        return sps.csr_matrix((A.data, A.indices, A.indptr), shape=A.shape)
    else:
        return A.copy()




def slice_indices(
    A: sps.spmatrix, slice_ind: np.ndarray, return_array_ind: bool = False
) -> Union[np.ndarray, tuple[np.ndarray, Union[np.ndarray, slice]]]:
    assert A.getformat() == "csc" or A.getformat() == "csr"
    if np.asarray(slice_ind).dtype == "bool":
        if slice_ind.size != A.indptr.size - 1:
            raise IndexError("boolean index did not match indexed array")
        slice_ind = np.where(slice_ind)[0]
    if isinstance(slice_ind, int):
        array_ind = slice(A.indptr[int(slice_ind)], A.indptr[int(slice_ind + 1)])
        indices: np.ndarray = A.indices[array_ind]
    elif slice_ind.size == 1:
        array_ind = slice(A.indptr[int(slice_ind)], A.indptr[int(slice_ind + 1)])
        indices = A.indices[array_ind]
    else:
        array_ind = mcolon(A.indptr[slice_ind], A.indptr[slice_ind + 1])
        indices = A.indices[array_ind]
    if return_array_ind:
        return indices, array_ind
    else:
        return indices


def slice_mat(A: sps.spmatrix, ind: np.ndarray) -> sps.spmatrix:
    assert A.getformat() == "csc" or A.getformat() == "csr"

    if np.asarray(ind).dtype == "bool":
        if ind.size != A.indptr.size - 1:
            raise IndexError("boolean index did not match indexed array")
        ind = np.where(ind)[0]
    if isinstance(ind, int):
        N = 1
        indptr = np.zeros(2)
        ind_slice = slice(A.indptr[int(ind)], A.indptr[int(ind + 1)])
    elif ind.size == 1:
        N = 1
        indptr = np.zeros(2)
        ind_slice = slice(A.indptr[int(ind)], A.indptr[int(ind + 1)])
    else:
        N = ind.size
        indptr = np.zeros(ind.size + 1)
        ind_slice = mcolon(A.indptr[ind], A.indptr[ind + 1])
    indices = A.indices[ind_slice]
    indptr[1:] = np.cumsum(A.indptr[ind + 1] - A.indptr[ind])
    data = A.data[ind_slice]

    if A.getformat() == "csc":
        return sps.csc_matrix((data, indices, indptr), shape=(A.shape[0], N))
    elif A.getformat() == "csr":
        return sps.csr_matrix((data, indices, indptr), shape=(N, A.shape[1]))


def optimized_compressed_storage(A: sps.spmatrix) -> sps.spmatrix:
    if A.shape[0] > A.shape[1]:
        return A.tocsc()
    else:
        return A.tocsr()


def csr_matrix_from_blocks(
    data: np.ndarray, block_size: int, num_blocks: int
) -> sps.spmatrix:
    return _csx_matrix_from_blocks(data, block_size, num_blocks, sps.csr_matrix)




def _csx_matrix_from_blocks(
    data: np.ndarray, block_size: int, num_blocks: int, matrix_format
) -> sps.spmatrix:
    if not data.size == block_size**2 * num_blocks:
        raise ValueError("Incompatible input to generate block matrix")

    indptr = np.arange(0, block_size**2 * num_blocks + 1, block_size)

    if block_size > 1:
        base = np.tile(
            np.tile(np.arange(block_size), (block_size, 1)).reshape((1, -1)), num_blocks
        )[0]
        block_increase = (
            np.tile(np.arange(num_blocks), (block_size**2, 1)).reshape(
                (1, -1), order="F"
            )[0]
            * block_size
        )
        indices = base + block_increase
    else:
        indices = np.arange(num_blocks, dtype=int)
    mat = matrix_format(
        (data, indices, indptr),
        shape=(num_blocks * block_size, num_blocks * block_size),
    )
    return mat


def invert_diagonal_blocks(
    mat: sps.spmatrix, s: np.ndarray, method: Optional[str] = None
) -> sps.spmatrix:

    def invert_diagonal_blocks_python(a: sps.spmatrix, sz: np.ndarray) -> np.ndarray:
        v = np.zeros(np.sum(np.square(sz)))
        p1 = 0
        p2 = 0
        for b in range(sz.size):
            n = sz[b]
            n2 = n * n
            i = p1 + np.arange(n + 1)
            v[p2 + np.arange(n2)] = np.linalg.inv(
                a[i[0] : i[-1], i[0] : i[-1]].A
            ).ravel()
            p1 = p1 + n
            p2 = p2 + n2
        return v

    def invert_diagonal_blocks_numba(a: sps.csr_matrix, size: np.ndarray) -> np.ndarray:
        try:
            import numba
        except ImportError:
            raise ImportError("Numba not available on the system")
        a.sorted_indices()
        ptr = a.indptr
        indices = a.indices
        dat = a.data

        @numba.njit("f8[:](i4[:],i4[:],f8[:],i8[:])", cache=True, parallel=True)
        def inv_python(indptr, ind, data, sz):
            block_row_starts_ind = np.zeros(sz.size, dtype=np.int32)
            block_row_starts_ind[1:] = np.cumsum(sz[:-1])

            num_cols_per_row = indptr[1:] - indptr[0:-1]
            row_cols_start_ind = np.zeros(num_cols_per_row.size + 1, dtype=np.int32)
            row_cols_start_ind[1:] = np.cumsum(num_cols_per_row)

            full_block_starts_ind = np.zeros(sz.size + 1, dtype=np.int32)
            full_block_starts_ind[1:] = np.cumsum(np.square(sz))
            inv_vals = np.zeros(np.sum(np.square(sz)))

            for iter1 in numba.prange(sz.size):
                n = sz[iter1]

                loc_mat = np.zeros((n, n))
                for iter2 in range(n):
                    global_row = block_row_starts_ind[iter1] + iter2
                    data_counter = row_cols_start_ind[global_row]

                    for _ in range(
                        num_cols_per_row[iter2 + block_row_starts_ind[iter1]]
                    ):
                        loc_col = ind[data_counter] - block_row_starts_ind[iter1]
                        loc_mat[iter2, loc_col] = data[data_counter]
                        data_counter += 1
                inv_mat = np.ravel(np.linalg.inv(loc_mat))

                loc_ind = np.arange(
                    full_block_starts_ind[iter1], full_block_starts_ind[iter1 + 1]
                )
                inv_vals[loc_ind] = inv_mat

            return inv_vals

        v = inv_python(ptr, indices, dat, size)
        return v

    s = s[s > 0]
    if method == "numba" or method is None:
        try:
            inv_vals = invert_diagonal_blocks_numba(mat, s)
        except np.linalg.LinAlgError:
            raise ValueError("Error in inversion of local linear systems")
    elif method == "python":
        inv_vals = invert_diagonal_blocks_python(mat, s)
    else:
        raise ValueError(f"Unknown type of block inverter {method}")
    ia = block_diag_matrix(inv_vals, s)
    return ia


def block_diag_matrix(vals: np.ndarray, sz: np.ndarray) -> sps.spmatrix:
    row, _ = block_diag_index(sz)
    indptr = np.hstack((np.zeros(1), np.cumsum(rldecode(sz, sz)))).astype("int32")
    return sps.csr_matrix((vals, row, indptr))


def block_diag_index(
    m: np.ndarray, n: Optional[np.ndarray] = None
) -> tuple[np.ndarray, np.ndarray]:
    if n is None:
        n = m
    start = np.hstack((np.zeros(1, dtype="int"), m))
    pos = np.cumsum(start)
    p1 = pos[0:-1]
    p2 = pos[1:] - 1
    p1_full = rldecode(p1, n)
    p2_full = rldecode(p2, n)

    i = mcolon(p1_full, p2_full + 1)
    sumn = np.arange(np.sum(n))
    m_n_full = rldecode(m, n)
    j = rldecode(sumn, m_n_full)
    return i, j


def rlencode(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    comp = A[::, 0:-1] != A[::, 1::]
    i = np.any(comp, axis=0)
    i = np.hstack((np.argwhere(i).ravel(), (A.shape[1] - 1)))

    num = np.diff(np.hstack((np.array([-1]), i)))

    return A[::, i], num


def rldecode(A: np.ndarray, n: np.ndarray) -> np.ndarray:
    r = n > 0
    i = np.cumsum(np.hstack((np.zeros(1, dtype=int), n[r])), dtype=int)
    j = np.zeros(i[-1], dtype=int)
    j[i[1:-1:]] = 1
    B = A[np.cumsum(j)]
    return B
