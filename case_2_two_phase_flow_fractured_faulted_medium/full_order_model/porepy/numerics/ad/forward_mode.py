from __future__ import annotations

from typing import Union

import numpy as np
import scipy.sparse as sps

import porepy as pp


AdType = Union[float, np.ndarray, sps.spmatrix, "AdArray"]

__all__ = ["initAdArrays", "AdArray"]


def initAdArrays(variables: list[np.ndarray]) -> list[AdArray]:
    num_values_per_variable = [v.size for v in variables]
    ad_arrays: list[AdArray] = []

    for i, val in enumerate(variables):
        n = num_values_per_variable[i]
        jac = [sps.csc_matrix((n, m)) for m in num_values_per_variable]
        jac[i] = sps.diags(np.ones(num_values_per_variable[i])).tocsr()
        jac = sps.bmat([jac])
        ad_arrays.append(AdArray(val, jac))

    return ad_arrays


class AdArray:
    def __init__(self, val: np.ndarray, jac: sps.spmatrix) -> None:
        if val.ndim != 1:
            raise ValueError("The Ad array value should be one dimensional")
        if jac.shape[0] != val.size:
            raise ValueError(
                "The Jacobian matrix should have one row per array degree of freedom"
            )

        self.val: np.ndarray = val.astype(float)

        self.jac: sps.spmatrix = jac.astype(float)

    def __repr__(self) -> str:
        s = f"Ad array of size {self.val.size}\n"
        s += f"Jacobian is of size {self.jac.shape} and has {self.jac.data.size}"
        s += " elements"
        return s

    def __add__(self, other: AdType) -> AdArray:
        if isinstance(other, (int, float)):
            return AdArray(self.val + float(other), self.jac)

        elif isinstance(other, np.ndarray):
            if other.ndim != 1:
                raise ValueError("Only 1d numpy arrays can be added to AdArrays")
            return AdArray(self.val + other, self.jac)

        elif isinstance(other, sps.spmatrix):
            raise ValueError("Sparse matrices cannot be added to AdArrays")

        elif isinstance(other, pp.ad.AdArray):
            if self.val.size != other.val.size or self.jac.shape != other.jac.shape:
                raise ValueError("Incompatible sizes for AdArray addition")
            return AdArray(self.val + other.val, self.jac + other.jac)

        else:
            raise ValueError(f"Unknown type {type(other)} for AdArray addition")

    def __radd__(self, other: AdType) -> AdArray:
        return self.__add__(other)

    def __sub__(self, other: AdType) -> AdArray:
        return self.__add__(-other)

    def __rsub__(self, other: AdType) -> AdArray:
        return -self.__sub__(other)

    def __mul__(self, other: AdType) -> AdArray:
        if isinstance(other, (int, float)):
            return AdArray(self.val * other, self.jac * other)

        elif isinstance(other, np.ndarray):
            if other.ndim != 1:
                raise ValueError(
                    "Only 1d numpy arrays can be multiplied elementwise with AdArrays."
                )
            new_val = self.val * other
            new_jac = self._diagvec_mul_jac(other)
            return AdArray(new_val, new_jac)

        elif isinstance(other, sps.spmatrix):
            raise ValueError(
                """Sparse matrices cannot be multiplied with  AdArrays elementwise.
                Did you mean to use the @ operator?
                """
            )

        elif isinstance(other, pp.ad.AdArray):
            if self.val.size != other.val.size or self.jac.shape != other.jac.shape:
                raise ValueError(
                    "Incompatible sizes for AdArray elementwise multiplication."
                )

            new_val = self.val * other.val
            new_jac = self._diagvec_mul_jac(other.val) + other._diagvec_mul_jac(
                self.val
            )
            return AdArray(new_val, new_jac)

        else:
            raise ValueError(
                f"Unknown type {type(other)} for AdArray elementwise multiplication."
            )

    def __rmul__(self, other: AdType) -> AdArray:
        if isinstance(other, (float, sps.spmatrix, np.ndarray, int)):
            return self.__mul__(other)

        elif isinstance(other, pp.ad.AdArray):
            raise RuntimeError(
                "Something went wrong when multiplying two AdArrays elementwise."
            )
        else:
            raise ValueError(
                f"Unknown type {type(other)} for AdArray elementwise multiplication."
            )

    def __pow__(self, other: AdType) -> AdArray:
        if isinstance(other, (int, float)):
            new_val = self.val**other

            new_jac = self._diagvec_mul_jac(float(other) * self.val ** float(other - 1))
            return AdArray(new_val, new_jac)

        elif isinstance(other, np.ndarray):
            if other.ndim != 1:
                raise ValueError(
                    "AdArrays can only be raised to powers of 1d numpy arrays."
                )
            new_val = self.val ** other.astype(float)
            new_jac = self._diagvec_mul_jac(other * (self.val ** (other - 1)))
            return AdArray(new_val, new_jac)

        elif isinstance(other, sps.spmatrix):
            raise ValueError("Cannot raise AdArrays to power of sparse matrices.")

        elif isinstance(other, pp.ad.AdArray):
            if self.val.size != other.val.size or self.jac.shape != other.jac.shape:
                raise ValueError("Incompatible sizes for AdArray power.")

            new_val = self.val ** other.val.astype(float)
            new_jac = self._diagvec_mul_jac(
                other.val * self.val ** (other.val.astype(float) - 1.0)
            ) + other._diagvec_mul_jac(
                self.val ** other.val.astype(float) * np.log(self.val)
            )

            return AdArray(new_val, new_jac)

        else:
            raise ValueError(f"Unknown type {type(other)} for AdArray power.")

    def __rpow__(self, other: AdType) -> AdArray:
        if isinstance(other, (int, float)):
            new_val = float(other) ** self.val
            new_jac = self._diagvec_mul_jac(
                (float(other) ** self.val) * np.log(float(other))
            )
            return AdArray(new_val, new_jac)

        elif isinstance(other, np.ndarray):
            if other.ndim != 1:
                raise ValueError(
                    "Only 1d numpy arrays can be raised to the power of an AdArray."
                )
            new_val = other.astype(float) ** self.val
            new_jac = self._diagvec_mul_jac((other**self.val) * np.log(other))
            return AdArray(new_val, new_jac)

        elif isinstance(other, sps.spmatrix):
            raise ValueError("Cannot raise sparse matrices to the power of Ad arrays.")

        elif isinstance(other, pp.ad.AdArray):
            if self.val.size != other.val.size or self.jac.shape != other.jac.shape:
                raise ValueError("Incompatible sizes for AdArray power.")

            return other.__pow__(self)

        else:
            raise ValueError(f"Unknown type {type(other)} for AdArray power.")

    def __truediv__(self, other: AdType) -> AdArray:
        if isinstance(other, (int, float)):
            new_val = self.val / float(other)
            new_jac = self.jac / float(other)
            return AdArray(new_val, new_jac)

        elif isinstance(other, np.ndarray):
            if other.ndim != 1:
                raise ValueError("AdArrays can only be divided by 1d numpy arrays.")

            new_val = self.val * other.astype(float) ** (-1.0)
            new_jac = self._diagvec_mul_jac(other.astype(float) ** (-1.0))
            return AdArray(new_val, new_jac)

        elif isinstance(other, sps.spmatrix):
            raise ValueError("AdArrays cannot be divided by sparse matrices.")

        elif isinstance(other, pp.ad.AdArray):
            if self.val.size != other.val.size or self.jac.shape != other.jac.shape:
                raise ValueError("Incompatible sizes for AdArray division.")

            return self.__mul__(other.__pow__(-1.0))

        else:
            raise ValueError(f"Unknown type {type(other)} for AdArray division.")

    def __rtruediv__(self, other: AdType) -> AdArray:
        if isinstance(other, (float, int, np.ndarray, sps.spmatrix)):
            return self.__pow__(-1.0) * other

        elif isinstance(other, pp.ad.AdArray):
            if self.val.size != other.val.size or self.jac.shape != other.jac.shape:
                raise ValueError("Incompatible sizes for AdArray division.")

            return other.__mul__(self.__pow__(-1.0))

        else:
            raise ValueError(f"Unknown type {type(other)} for AdArray division.")

    def __matmul__(self, other: AdType) -> AdArray:
        if isinstance(other, (int, float)):
            return self.__mul__(float(other))

        elif isinstance(other, (np.ndarray, pp.ad.AdArray)):
            raise ValueError(
                """Cannot perform matrix multiplication between an AdArray and a"""
                f""" {type(other)}."""
            )

        elif isinstance(other, sps.spmatrix):
            raise ValueError(
                """AdArrays should only be left-multiplied by sparse matrices."""
            )

        else:
            raise ValueError(f"Unknown type {type(other)} for AdArray multiplication.")

    def __rmatmul__(self, other):
        if isinstance(other, (int, float)):
            return self.__mul__(float(other))

        if isinstance(other, (np.ndarray, AdArray)):
            raise ValueError(
                """Cannot perform matrix multiplication between an AdArray and a"""
                f""" {type(other)}."""
            )

        elif isinstance(other, sps.spmatrix):
            if self.jac.shape[0] != other.shape[1]:
                raise ValueError(
                    """Dimension mismatch between sparse matrix and AdArray during
                    matrix multiplication."""
                )
            new_val = other @ self.val
            new_jac = other @ self.jac
            return AdArray(new_val, new_jac)

        else:
            raise ValueError(f"Unknown type {type(other)} for AdArray multiplication.")

    def __neg__(self):
        b = self.copy()
        b.val = -b.val
        b.jac = -b.jac
        return b

    def copy(self) -> AdArray:
        b = AdArray(self.val.copy(), self.jac.copy())
        return b

    def _diagvec_mul_jac(self, a: np.ndarray) -> sps.spmatrix:
        A = sps.diags(a)

        return A * self.jac

