from __future__ import annotations

import abc
from functools import partial
from typing import Callable, Optional, Type

import numpy as np
import scipy.sparse as sps

import porepy as pp
from porepy.numerics.ad.forward_mode import AdArray

from .operators import Operator, Tree


__all__ = [
    "Function",
    "ConstantFunction",
    "DiagonalJacobianFunction",
    "InterpolatedFunction",
    "ADmethod",
]


class AbstractFunction(Operator):
    def __init__(
        self,
        func: Callable,
        name: str,
        array_compatible: bool = False,
        ad_compatible: bool = False,
    ):

        self.func: Callable = func

        self.array_compatible: bool = array_compatible

        self._operation: Operator.Operations = (
            Operator.Operations.approximate
        )

        self._name: str = name if name is not None else ""

        self._set_tree()

    def __call__(self, *args: pp.ad.Operator | AdArray) -> pp.ad.Operator:
        children = [self, *args]
        op = Operator(tree=Tree(self._operation, children=children))
        return op

    def __repr__(self) -> str:
        s = f"AD Operator function '{self._name}'"
        return s

    def __mul__(self, other):
        raise RuntimeError(
            "AD Operator functions are meant to be called, not multiplied."
        )

    def __add__(self, other):
        raise RuntimeError("AD Operator functions are meant to be called, not added.")

    def __sub__(self, other):
        raise RuntimeError(
            "AD Operator functions are meant to be called, not subtracted."
        )

    def __rsub__(self, other):
        raise RuntimeError(
            "AD Operator functions are meant to be called, not subtracted."
        )

    def __div__(self, other):
        raise RuntimeError("AD Operator functions are meant to be called, not divided.")

    def __truediv__(self, other):
        raise RuntimeError("AD Operator functions are meant to be called, not divided.")

    def parse(self, md: pp.MixedDimensionalGrid):
        return self

    @abc.abstractmethod
    def get_values(self, *args: AdArray) -> np.ndarray:
        pass

    @abc.abstractmethod
    def get_jacobian(self, *args: AdArray) -> sps.spmatrix:
        pass


class AbstractJacobianFunction(AbstractFunction):
    def get_values(self, *args: AdArray) -> np.ndarray:
        vals = (arg.val for arg in args)

        if self.array_compatible:
            return self.func(*vals)
        else:

            return np.array([self.func(*vals_i) for vals_i in zip(*vals)])


class Function(AbstractFunction):
    def __init__(self, func: Callable, name: str, array_compatible: bool = True):
        super().__init__(func, name, array_compatible)
        self._operation = Operator.Operations.evaluate
        self.ad_compatible = True

    def get_values(self, *args: AdArray) -> np.ndarray:
        result = self.func(*args)

        return result.val

    def get_jacobian(self, *args: AdArray) -> np.ndarray:
        result = self.func(*args)

        return result.jac


class ConstantFunction(AbstractFunction):
    def __init__(self, name: str, values: np.ndarray):
        def func(*args):
            return values

        super().__init__(func, name)
        self._values = values

    def get_values(self, *args: AdArray) -> np.ndarray:
        return self._values

    def get_jacobian(self, *args: AdArray) -> sps.spmatrix:
        return 0.0


class DiagonalJacobianFunction(AbstractJacobianFunction):
    def __init__(
        self,
        func: Callable,
        name: str,
        multipliers: float | list[float],
        array_compatible: bool = False,
    ):
        super().__init__(func, name, array_compatible)
        if isinstance(multipliers, list):
            self._multipliers = [float(val) for val in multipliers]
        else:
            self._multipliers = [float(multipliers)]

    def get_jacobian(self, *args: AdArray) -> sps.spmatrix:
        jac = args[0].jac * self._multipliers[0]

        if len(args) > 1:
            for arg, L in zip(args[1:], self._multipliers[1:]):
                jac += arg.jac * L

        return jac


class InterpolatedFunction(AbstractFunction):
    def __init__(
        self,
        func: Callable,
        name: str,
        min_val: np.ndarray,
        max_val: np.ndarray,
        npt: np.ndarray,
        order: int = 1,
        preval: bool = False,
        array_compatible: bool = False,
    ):
        super().__init__(func, name, array_compatible)

        self.order: int = order

        self._prevaluated: bool = preval
        self._table: pp.InterpolationTable

        if self.order == 1:
            if self._prevaluated:
                self._table = pp.InterpolationTable(min_val, max_val, npt, func)
            else:
                dx = (max_val - min_val) / npt
                self._table = pp.AdaptiveInterpolationTable(
                    dx, base_point=min_val, function=func, dim=1
                )
        else:
            raise NotImplementedError(
                f"Interpolation of order {self.order} not implemented."
            )

    def get_values(self, *args: AdArray) -> np.ndarray:
        X = np.vstack([x.val for x in args])
        return self._table.interpolate(X)

    def get_jacobian(self, *args: AdArray) -> sps.spmatrix:
        X = np.vstack([x.val for x in args])
        jac = sps.csr_matrix(args[0].jac.shape)

        for axis, arg in enumerate(args):
            partial_jac = arg.jac
            partial_jac.data = self._table.gradient(X, axis)[0]

            jac += partial_jac

        return jac


class ADmethod:
    def __init__(
        self,
        func: Optional[Callable] = None,
        ad_function_type: Type[AbstractFunction] = Function,
        operator_kwargs: dict = {},
    ) -> None:
        self._func = func
        self._explicit_init = func is None
        self._bound_to: Optional[object] = None
        self._ad_func_type = ad_function_type
        self._op_kwargs = operator_kwargs

    def __call__(self, *args, **kwargs) -> ADmethod | pp.ad.Operator:
        if self._func is None:
            self._func = args[0]

        if self._explicit_init:
            return ADmethod(
                func=self._func,
                ad_function_type=self._ad_func_type,
                operator_kwargs=self._op_kwargs,
            )


        if self._bound_to is None:
            wrapped_function = self.ad_wrapper(*args, **kwargs)
        elif self._bound_to == args[0]:
            wrapped_function = self.ad_wrapper(*args[1:], **kwargs)
        else:
            raise ValueError(
                "Calling bound decorator "
                + str(self)
                + " with unknown instance "
                + str(args[0])
                + "\n This decorator is bound to "
                + str(self._bound_to)
            )

        return wrapped_function

    def __get__(self, binding_instance: object, binding_type: type) -> Callable:
        self._bound_to = binding_instance
        return partial(self.__call__, binding_instance)

    def ad_wrapper(self, *args, **kwargs) -> Operator:
        assert self._func is not None

        if self._bound_to is None:
            operator_func = self._func
        else:
            operator_func = partial(self._func, self._bound_to)

        if "name" not in self._op_kwargs.keys():
            name = "ADmethod-"
            name += (
                str(self._ad_func_type.__qualname__)
                + "-decorating-"
                + str(self._func.__qualname__)
            )
            self._op_kwargs.update({"name": name})

        wrapping_operator = self._ad_func_type(func=operator_func, **self._op_kwargs)

        return wrapping_operator(*args, **kwargs)
