from __future__ import annotations

from typing import Callable

import numpy as np
import scipy.sparse as sps

import porepy as pp
from porepy.numerics.ad.forward_mode import AdArray

__all__ = [
    "exp",
    "log",
    "sign",
    "abs",
    "l2_norm",
    "sin",
    "cos",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "sinh",
    "cosh",
    "tanh",
    "arcsinh",
    "arccosh",
    "arctanh",
    "heaviside",
    "heaviside_smooth",
    "RegularizedHeaviside",
    "maximum",
    "characteristic_function",
]


def exp(var):
    if isinstance(var, AdArray):
        val = np.exp(var.val)
        der = var._diagvec_mul_jac(np.exp(var.val))
        return AdArray(val, der)
    else:
        return np.exp(var)


def log(var):
    if isinstance(var, AdArray):
        val = np.log(var.val)
        der = var._diagvec_mul_jac(1 / var.val)
        return AdArray(val, der)
    else:
        return np.log(var)


def sign(var):
    if not isinstance(var, AdArray):
        return np.sign(var)
    else:
        return np.sign(var.val)


def abs(var):
    if isinstance(var, AdArray):
        val = np.abs(var.val)
        jac = var._diagvec_mul_jac(sign(var))
        return AdArray(val, jac)
    else:
        return np.abs(var)


def l2_norm(dim: int, var: pp.ad.AdArray) -> pp.ad.AdArray:
    if dim == 1:
        return pp.ad.functions.abs(var)
    resh = np.reshape(var.val, (dim, -1), order="F")
    vals = np.linalg.norm(resh, axis=0)
    tol = 1e-12
    nonzero_inds = vals > tol
    jac_vals = np.zeros(resh.shape)
    jac_vals[:, nonzero_inds] = resh[:, nonzero_inds] / vals[nonzero_inds]
    dim_size = var.val.size
    assert dim_size % dim == 0
    size = int(dim_size / dim)
    local_inds_t = np.arange(dim_size)
    if size == 0:
        local_inds_n = np.empty(0, dtype=np.int32)
    else:
        local_inds_n = np.array(np.kron(np.arange(size), np.ones(dim)), dtype=np.int32)
    norm_jac = sps.csr_matrix(
        (jac_vals.ravel("F"), (local_inds_n, local_inds_t)),
        shape=(size, dim_size),
    )
    jac = norm_jac * var.jac
    return pp.ad.AdArray(vals, jac)


def sin(var):
    if isinstance(var, AdArray):
        val = np.sin(var.val)
        jac = var._diagvec_mul_jac(np.cos(var.val))
        return AdArray(val, jac)
    else:
        return np.sin(var)


def cos(var):
    if isinstance(var, AdArray):
        val = np.cos(var.val)
        jac = var._diagvec_mul_jac(-np.sin(var.val))
        return AdArray(val, jac)
    else:
        return np.cos(var)


def tan(var):
    if isinstance(var, AdArray):
        val = np.tan(var.val)
        jac = var._diagvec_mul_jac((np.cos(var.val) ** 2) ** (-1))
        return AdArray(val, jac)
    else:
        return np.tan(var)


def arcsin(var):
    if isinstance(var, AdArray):
        val = np.arcsin(var.val)
        jac = var._diagvec_mul_jac((1 - var.val**2) ** (-0.5))
        return AdArray(val, jac)
    else:
        return np.arcsin(var)


def arccos(var):
    if isinstance(var, AdArray):
        val = np.arccos(var.val)
        jac = var._diagvec_mul_jac(-((1 - var.val**2) ** (-0.5)))
        return AdArray(val, jac)
    else:
        return np.arccos(var)


def arctan(var):
    if isinstance(var, AdArray):
        val = np.arctan(var.val)
        jac = var._diagvec_mul_jac((var.val**2 + 1) ** (-1))
        return AdArray(val, jac)
    else:
        return np.arctan(var)


def sinh(var):
    if isinstance(var, AdArray):
        val = np.sinh(var.val)
        jac = var._diagvec_mul_jac(np.cosh(var.val))
        return AdArray(val, jac)
    else:
        return np.sinh(var)


def cosh(var):
    if isinstance(var, AdArray):
        val = np.cosh(var.val)
        jac = var._diagvec_mul_jac(np.sinh(var.val))
        return AdArray(val, jac)
    else:
        return np.cosh(var)


def tanh(var):
    if isinstance(var, AdArray):
        val = np.tanh(var.val)
        jac = var._diagvec_mul_jac(np.cosh(var.val) ** (-2))
        return AdArray(val, jac)
    else:
        return np.tanh(var)


def arcsinh(var):
    if isinstance(var, AdArray):
        val = np.arcsinh(var.val)
        jac = var._diagvec_mul_jac((var.val**2 + 1) ** (-0.5))
        return AdArray(val, jac)
    else:
        return np.arcsinh(var)


def arccosh(var):
    if isinstance(var, AdArray):
        val = np.arccosh(var.val)
        den1 = (var.val - 1) ** (-0.5)
        den2 = (var.val + 1) ** (-0.5)
        jac = var._diagvec_mul_jac(den1 * den2)
        return AdArray(val, jac)
    else:
        return np.arccosh(var)


def arctanh(var):
    if isinstance(var, AdArray):
        val = np.arctanh(var.val)
        jac = var._diagvec_mul_jac((1 - var.val**2) ** (-1))
        return AdArray(val, jac)
    else:
        return np.arctanh(var)


def heaviside(var, zerovalue: float = 0.5):
    if isinstance(var, AdArray):
        return np.heaviside(var.val, zerovalue)
    else:
        return np.heaviside(var, zerovalue)


def heaviside_smooth(var, eps: float = 1e-3):
    if isinstance(var, AdArray):
        val = 0.5 * (1 + 2 * np.pi ** (-1) * np.arctan(var.val * eps ** (-1)))
        jac = var._diagvec_mul_jac(
            np.pi ** (-1) * eps * (eps**2 + var.val**2) ** (-1)
        )
        return AdArray(val, jac)
    else:
        return 0.5 * (1 + 2 * np.pi ** (-1) * np.arctan(var * eps ** (-1)))


class RegularizedHeaviside:
    def __init__(self, regularization: Callable):
        self._regularization = regularization

    def __call__(self, var, zerovalue: float = 0.5):
        if isinstance(var, AdArray):
            val = np.heaviside(var.val, 0.0)
            regularization = self._regularization(var)
            jac = regularization.jac
            return AdArray(val, jac)
        else:
            return np.heaviside(var)


def maximum(var_0: pp.ad.AdArray, var_1: pp.ad.AdArray | np.ndarray) -> pp.ad.AdArray:
    if not isinstance(var_0, AdArray) and not isinstance(var_1, AdArray):
        return np.maximum(var_0, var_1)

    zero_jac = 0
    if isinstance(var_0, AdArray):
        zero_jac = sps.csr_matrix(var_0.jac.shape)
    elif isinstance(var_1, AdArray):
        zero_jac = sps.csr_matrix(var_1.jac.shape)

    vals = []
    jacs = []
    for var in [var_0, var_1]:
        if isinstance(var, AdArray):
            v = var.val
            j = var.jac
        else:
            v = var
            j = zero_jac
        vals.append(v)
        jacs.append(j)

    if isinstance(vals[0], (float, int)):
        if isinstance(vals[1], (float, int)):
            val = np.max(vals)
            return pp.ad.AdArray(val, 0)
        else:
            vals[0] = np.ones_like(vals[1]) * vals[0]
    if isinstance(vals[1], (float, int)):
        vals[1] = np.ones_like(vals[0]) * vals[1]

    assert isinstance(vals[0], np.ndarray) and isinstance(vals[1], np.ndarray)
    inds = (vals[1] >= vals[0]).nonzero()[0]

    max_val = vals[0].copy()
    max_val[inds] = vals[1][inds]
    if isinstance(jacs[0], (float, int)):
        assert np.isclose(jacs[0], 0)
        assert np.isclose(jacs[1], 0)
        return pp.ad.AdArray(max_val, 0)

    max_jac = jacs[0].copy()

    if isinstance(max_jac, sps.spmatrix):
        if not max_jac.getformat() == "csc":
            max_jac = max_jac.tocsr()
        lines = pp.matrix_operations.slice_mat(jacs[1].tocsr(), inds)
        pp.matrix_operations.merge_matrices(max_jac, lines, inds, max_jac.getformat())
    else:
        max_jac[inds] = jacs[1][inds]

    return pp.ad.AdArray(max_val, max_jac)


def characteristic_function(tol: float, var: pp.ad.AdArray):
    vals = np.zeros(var.val.size)
    zero_inds = np.isclose(var.val, 0, atol=tol)
    vals[zero_inds] = 1
    jac = sps.csr_matrix(var.jac.shape)
    return pp.ad.AdArray(vals, jac)
