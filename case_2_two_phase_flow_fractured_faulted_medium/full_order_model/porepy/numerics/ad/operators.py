from __future__ import annotations

import copy
from enum import Enum, EnumMeta
from functools import reduce
from itertools import count
from typing import Any, Literal, Optional, Sequence, Union, overload

import numpy as np
import scipy.sparse as sps

import porepy as pp

from . import _ad_utils
from .forward_mode import AdArray, initAdArrays


__all__ = [
    "Operator",
    "SparseArray",
    "DenseArray",
    "TimeDependentDenseArray",
    "Scalar",
    "Variable",
    "MixedDimensionalVariable",
    "sum_operator_list",
]

GridLike = Union[pp.Grid, pp.MortarGrid]




class Operator:
    Operations: EnumMeta = Enum(
        "Operations",
        [
            "void",
            "add",
            "sub",
            "mul",
            "rmul",
            "matmul",
            "div",
            "rdiv",
            "evaluate",
            "approximate",
            "pow",
            "rpow",
        ],
    )

    def __init__(
        self,
        name: Optional[str] = None,
        subdomains: Optional[list[pp.Grid]] = None,
        interfaces: Optional[list[pp.MortarGrid]] = None,
        tree: Optional[Tree] = None,
    ) -> None:


        self.interfaces: list[pp.MortarGrid] = [] if interfaces is None else interfaces

        self.subdomains: list[pp.Grid] = [] if subdomains is None else subdomains

        self._name = name if name is not None else ""

        self._set_tree(tree)

    @property
    def name(self) -> str:
        return self._name

    def _set_tree(self, tree=None):
        if tree is None:
            self.tree = Tree(Operator.Operations.void)
        else:
            self.tree = tree


    def is_leaf(self) -> bool:
        return len(self.tree.children) == 0

    def set_name(self, name: str) -> None:
        self._name = name

    def previous_timestep(self) -> pp.ad.Operator:
        def _traverse_tree(op: Operator) -> Operator:
            children = op.tree.children

            if len(children) == 0:
                if isinstance(
                    op, (Variable, MixedDimensionalVariable, TimeDependentDenseArray)
                ):
                    return op.previous_timestep()

                else:
                    return op
            else:
                new_children: list[Operator] = list()
                for ci, child in enumerate(children):
                    new_children.append(_traverse_tree(child))

                new_tree = Tree(op.tree.op, children=new_children)

                subdomains = getattr(op, "subdomains", [])
                interfaces = getattr(op, "interfaces", [])

                new_op = Operator(
                    name=op._name,
                    subdomains=subdomains,
                    interfaces=interfaces,
                    tree=new_tree,
                )
                return new_op

        prev_time = _traverse_tree(self)

        return prev_time

    def parse(self, mdg: pp.MixedDimensionalGrid) -> Any:
        raise NotImplementedError("This type of operator cannot be parsed right away")

    def _parse_operator(self, op: Operator, mdg: pp.MixedDimensionalGrid):
        if isinstance(op, pp.ad.Variable) or isinstance(
            op, Variable
        ):

            if isinstance(op, pp.ad.MixedDimensionalVariable) or isinstance(
                op, MixedDimensionalVariable
            ):
                if op.prev_time:
                    return self._prev_vals[op.id]
                elif op.prev_iter:
                    return self._prev_iter_vals[op.id]
                else:
                    return self._ad[op.id]
            else:
                if op.prev_time:
                    return self._prev_vals[op.id]
                elif op.prev_iter or not (
                    op.id in self._ad
                ):
                    return self._prev_iter_vals[op.id]
                else:
                    return self._ad[op.id]
        elif isinstance(op, pp.ad.AdArray):
            return op

        elif op.is_leaf():


            return op.parse(mdg)

        tree = op.tree
        results = [self._parse_operator(child, mdg) for child in tree.children]

        if tree.op == Operator.Operations.add:
            assert len(results) == 2

            if isinstance(results[0], np.ndarray):
                results = results[::-1]
            try:
                return results[0] + results[1]
            except ValueError as exc:
                msg = self._get_error_message("adding", tree, results)
                raise ValueError(msg) from exc

        elif tree.op == Operator.Operations.sub:
            assert len(results) == 2

            factor = 1.0
            if isinstance(results[0], np.ndarray):
                results = results[::-1]
                factor = -1.0
            try:
                return factor * (results[0] - results[1])
            except ValueError as exc:
                msg = self._get_error_message("subtracting", tree, results)
                raise ValueError(msg) from exc

        elif tree.op == Operator.Operations.mul:
            assert len(results) == 2

            if isinstance(results[0], np.ndarray) and isinstance(
                results[1], (pp.ad.AdArray, pp.ad.forward_mode.AdArray)
            ):
                results = results[::-1]
            try:
                return results[0] * results[1]
            except ValueError as exc:
                msg = self._get_error_message("multiplying", tree, results)
                raise ValueError(msg) from exc

        elif tree.op == Operator.Operations.div:
            try:
                if isinstance(results[0], np.ndarray) and isinstance(
                    results[1], (pp.ad.AdArray, pp.ad.forward_mode.AdArray)
                ):
                    return results[1].__rtruediv__(results[0])
                else:
                    return results[0] / results[1]
            except ValueError as exc:
                msg = self._get_error_message("dividing", tree, results)
                raise ValueError(msg) from exc

        elif tree.op == Operator.Operations.pow:
            try:
                if isinstance(results[0], np.ndarray) and isinstance(
                    results[1], (pp.ad.AdArray, pp.ad.forward_mode.AdArray)
                ):
                    return results[1].__rpow__(results[0])
                else:
                    return results[0] ** results[1]
            except ValueError as exc:
                msg = self._get_error_message("raising to a power", tree, results)
                raise ValueError(msg) from exc

        elif tree.op == Operator.Operations.matmul:
            try:
                if isinstance(results[0], np.ndarray) and isinstance(
                    results[1], (pp.ad.AdArray, pp.ad.forward_mode.AdArray)
                ):
                    return results[1].__rmatmul__(results[0])
                else:
                    return results[0] @ results[1]
            except ValueError as exc:
                msg = self._get_error_message("matrix multiplying", tree, results)
                raise ValueError(msg) from exc

        elif tree.op == Operator.Operations.evaluate:
            assert len(results) > 1
            func_op = results[0]

            if func_op.ad_compatible:

                return func_op.func(*results[1:])


            else:
                try:
                    val = func_op.get_values(*results[1:])
                    jac = func_op.get_jacobian(*results[1:])

                except Exception as exc:
                    msg = "Ad parsing: Error evaluating operator function:\n"
                    msg += func_op._parse_readable()
                    raise ValueError(msg) from exc
                return AdArray(val, jac)

        else:
            raise ValueError(f"Encountered unknown operator {tree.op}")

    def _get_error_message(self, operation: str, tree, results: list) -> str:
        msg_0 = tree.children[0]._parse_readable()
        msg_1 = tree.children[1]._parse_readable()

        nl = "\n"
        msg = f"Ad parsing: Error when {operation}\n\n"
        msg += "Information on names given to the operators involved: \n"
        if len(self.name) > 0:
            msg += f"Name of the intended result: {self.name}\n"
        else:
            msg += "The intended result is not named\n"
        if len(tree.children[0].name) > 0:
            msg += f"Name of the first argument: {tree.children[0].name}\n"
        else:
            msg += "The first argument is not named\n"
        if len(tree.children[1].name) > 0:
            msg += f"Name of the second argument: {tree.children[1].name}\n"
        else:
            msg += "The second argument is not named\n"
        msg += nl

        msg += "The first argument represents the expression:\n " + msg_0 + nl + nl
        msg += "The second argument represents the expression:\n " + msg_1 + nl

        if isinstance(results[0], sps.spmatrix):
            msg += f"First argument is a sparse matrix of size {results[0].shape}\n"
        elif isinstance(results[0], pp.ad.AdArray):
            msg += (
                f"First argument is an AdArray of size {results[0].val.size} "
                f" and Jacobian of shape  {results[0].jac.shape} \n"
            )
        elif isinstance(results[0], np.ndarray):
            msg += f"First argument is a numpy array of size {results[0].size}\n"

        if isinstance(results[1], sps.spmatrix):
            msg += f"Second argument is a sparse matrix of size {results[1].shape}\n"
        elif isinstance(results[1], pp.ad.AdArray):
            msg += (
                f"Second argument is an AdArray of size {results[1].val.size} "
                f" and Jacobian of shape  {results[1].jac.shape} \n"
            )
        elif isinstance(results[1], np.ndarray):
            msg += f"Second argument is a numpy array of size {results[1].size}\n"

        msg += nl
        msg += "Note that a size mismatch may be caused by an error in the definition\n"
        msg += "of the intended result, or in the definition of one of the arguments."
        return msg

    def _parse_readable(self) -> str:
        if self.is_leaf():
            return str(self)
        elif self._name is not None:
            return self._name

        tree = self.tree

        child_str = [child._parse_readable() for child in tree.children]

        is_func = False
        operator_str = None

        if tree.op == Operator.Operations.add:
            operator_str = "+"
        elif tree.op == Operator.Operations.sub:
            operator_str = "-"
        elif tree.op == Operator.Operations.mul:
            operator_str = "*"
        elif tree.op == Operator.Operations.matmul:
            operator_str = "@"
        elif tree.op == Operator.Operations.div:
            operator_str = "/"
        elif tree.op == Operator.Operations.pow:
            operator_str = "**"

        elif tree.op == Operator.Operations.evaluate:
            is_func = True

        if is_func:
            msg = f"{child_str[0]}("
            msg += ", ".join([f"{child}" for child in child_str[1:]])
            msg += ")"
            return msg
        elif operator_str is None:
            msg = "UNKNOWN parsing of operation on: "
            msg += ", ".join([f"{child}" for child in child_str])
            raise NotImplementedError(msg)
        else:
            return f"({child_str[0]} {operator_str} {child_str[1]})"


    def discretize(self, mdg: pp.MixedDimensionalGrid) -> None:
        unique_discretizations: dict[pp.discretization_type, list[GridLike]] = (
            self._identify_discretizations()
        )
        _ad_utils.discretize_from_list(unique_discretizations, mdg)

    def _identify_discretizations(
        self,
    ) -> dict[pp.discretization_type, list[GridLike]]:
        all_discr = self._identify_subtree_discretizations([])
        return _ad_utils.uniquify_discretization_list(all_discr)

    def _identify_subtree_discretizations(self, discr: list) -> list:
        if len(self.tree.children) > 0:
            for child in self.tree.children:
                discr += child._identify_subtree_discretizations([])

        if isinstance(self, _ad_utils.MergedOperator):
            discr.append(self)

        return discr


    def evaluate(
        self,
        system_manager: pp.ad.EquationSystem | pp.DofManager,
        state: Optional[np.ndarray] = None,
    ):
        mdg = system_manager.mdg

        (
            variable_dofs,
            variable_ids,
            is_prev_time,
            is_prev_iter,
        ) = self._identify_variables(system_manager)

        current_indices = []
        current_ids = []
        prev_indices = []
        prev_ids = []
        prev_iter_indices = []
        prev_iter_ids = []
        for ind, var_id, is_prev, is_prev_it in zip(
            variable_dofs, variable_ids, is_prev_time, is_prev_iter
        ):
            if is_prev:
                prev_indices.append(ind)
                prev_ids.append(var_id)
            elif is_prev_it:
                prev_iter_indices.append(ind)
                prev_iter_ids.append(var_id)
            else:
                current_indices.append(ind)
                current_ids.append(var_id)

        self._variable_dofs = current_indices
        self._variable_ids = current_ids
        self._prev_time_dofs = prev_indices
        self._prev_time_ids = prev_ids
        self._prev_iter_dofs = prev_iter_indices
        self._prev_iter_ids = prev_iter_ids


        prev_vals = system_manager.get_variable_values(time_step_index=0)

        if state is None:
            state = system_manager.get_variable_values(iterate_index=0)


        ad_vars = initAdArrays([state])[0]


        self._ad: dict[int, AdArray] = {}

        for var_id, dof in zip(self._variable_ids, self._variable_dofs):
            ncol = state.size
            nrow = np.unique(dof).size
            R = sps.coo_matrix(
                (np.ones(nrow), (np.arange(nrow), dof)), shape=(nrow, ncol)
            ).tocsr()
            self._ad[var_id] = R @ ad_vars


        prev_iter_vals_list = [state[ind] for ind in self._prev_iter_dofs]
        self._prev_iter_vals = {
            var_id: val
            for (var_id, val) in zip(self._prev_iter_ids, prev_iter_vals_list)
        }

        prev_vals_list = [prev_vals[ind] for ind in self._prev_time_dofs]
        self._prev_vals = {
            var_id: val for (var_id, val) in zip(self._prev_time_ids, prev_vals_list)
        }

        eq = self._parse_operator(self, mdg)

        return eq

    def _identify_variables(
        self,
        system_manager: pp.ad.EquationSystem | pp.DofManager,
        var: Optional[list] = None,
    ):
        variables = sorted(
            list(set(self._find_subtree_variables())),
            key=lambda var: var.id,
        )


        inds = []
        variable_ids = []
        prev_time = []
        prev_iter = []
        for variable in variables:
            ind_var = []
            prev_time.append(variable.prev_time)
            prev_iter.append(variable.prev_iter)

            if isinstance(variable, MixedDimensionalVariable):
                for i, sub_var in enumerate(variable.sub_vars):
                    if sub_var.prev_time or sub_var.prev_iter:
                        sub_var_known_to_eq_system: Variable = sub_var.original_variable
                    else:
                        sub_var_known_to_eq_system = sub_var

                    ind_var.append(system_manager.dofs_of([sub_var_known_to_eq_system]))
                    if i == 0:
                        variable_ids.append(variable.id)

                if len(variable.sub_vars) == 0:
                    variable_ids.append(variable.id)
            else:
                if variable.prev_iter or variable.prev_time:
                    variable_known_to_eq_system = variable.original_variable
                else:
                    variable_known_to_eq_system = variable

                ind_var.append(system_manager.dofs_of([variable_known_to_eq_system]))
                variable_ids.append(variable.id)

            if len(ind_var) > 0:
                inds.append(np.hstack([i for i in ind_var]))
            else:
                inds.append(np.array([], dtype=int))

        return inds, variable_ids, prev_time, prev_iter

    def _find_subtree_variables(self) -> Sequence[Variable]:
        if isinstance(self, Variable):
            return [self]
        else:
            sub_variables: list[Variable] = []
            for child in self.tree.children:
                if isinstance(child, Operator):
                    sub_variables += child._find_subtree_variables()

            var_list: list[Variable] = []
            for var in sub_variables:
                if isinstance(var, Variable):
                    var_list.append(var)
                elif isinstance(var, list):
                    for sub_var in var:
                        if isinstance(sub_var, Variable):
                            var_list.append(sub_var)
            return var_list


    def __str__(self) -> str:
        return self._name if self._name is not None else ""

    def __repr__(self) -> str:
        if self._name is None or len(self._name) == 0:
            s = "Operator with no name"
        else:
            s = f"Operator '{self._name}'"
        s += f" formed by {self.tree.op} with {len(self.tree.children)} children."
        return s

    def __add__(self, other: Operator) -> Operator:
        children = self._parse_other(other)
        return Operator(tree=Tree(Operator.Operations.add, children), name="+ operator")

    def __radd__(self, other: Operator) -> Operator:
        return self.__add__(other)

    def __sub__(self, other: Operator) -> Operator:
        children = self._parse_other(other)
        return Operator(tree=Tree(Operator.Operations.sub, children), name="- operator")

    def __rsub__(self, other: Operator) -> Operator:
        children = self._parse_other(other)
        children = [children[1], children[0]]
        return Operator(tree=Tree(Operator.Operations.sub, children), name="- operator")

    def __mul__(self, other: Operator) -> Operator:
        children = self._parse_other(other)
        return Operator(tree=Tree(Operator.Operations.mul, children), name="* operator")

    def __rmul__(self, other: Operator) -> Operator:
        children = self._parse_other(other)
        return Operator(
            tree=Tree(Operator.Operations.rmul, children), name="right * operator"
        )

    def __truediv__(self, other: Operator) -> Operator:
        children = self._parse_other(other)
        return Operator(tree=Tree(Operator.Operations.div, children), name="/ operator")

    def __rtruediv__(self, other: Operator) -> Operator:
        children = self._parse_other(other)
        return Operator(
            tree=Tree(Operator.Operations.rdiv, children), name="right / operator"
        )

    def __pow__(self, other: Operator) -> Operator:
        if isinstance(self, pp.ad.SparseArray) and isinstance(other, pp.ad.Scalar):
            raise ValueError("Cannot take SparseArray to the power of a Scalar.")
        elif isinstance(self, pp.ad.SparseArray) and isinstance(
            other, pp.ad.DenseArray
        ):
            raise ValueError("Cannot take SparseArray to the power of an DenseArray.")

        children = self._parse_other(other)
        return Operator(
            tree=Tree(Operator.Operations.pow, children), name="** operator"
        )

    def __rpow__(self, other: Operator) -> Operator:
        children = self._parse_other(other)
        return Operator(
            tree=Tree(Operator.Operations.rpow, children), name="reverse ** operator"
        )

    def __matmul__(self, other: Operator) -> Operator:
        children = self._parse_other(other)
        return Operator(
            tree=Tree(Operator.Operations.matmul, children), name="@ operator"
        )

    def __rmatmul__(self, other):
        children = self._parse_other(other)
        return Operator(
            tree=Tree(Operator.Operations.rmatmul, children), name="reverse @ operator"
        )

    def _parse_other(self, other):
        if isinstance(other, float) or isinstance(other, int):
            return [self, Scalar(other)]
        elif isinstance(other, np.ndarray):
            return [self, DenseArray(other)]
        elif isinstance(other, sps.spmatrix):
            return [self, SparseArray(other)]
        elif isinstance(other, Operator):
            return [self, other]
        elif isinstance(other, AdArray):
            return [self, other]
        else:
            raise ValueError(f"Cannot parse {other} as an AD operator")


class SparseArray(Operator):
    def __init__(self, mat: sps.spmatrix, name: Optional[str] = None) -> None:
        super().__init__(name=name)
        self._mat = mat
        self._mat.data = self._mat.data.astype(float)
        self._shape = mat.shape

    def __repr__(self) -> str:
        return f"Matrix with shape {self._mat.shape} and {self._mat.data.size} elements"

    def __str__(self) -> str:
        s = "Matrix "
        if self._name is not None:
            s += self._name
        return s

    def parse(self, mdg: pp.MixedDimensionalGrid) -> sps.spmatrix:
        return self._mat

    def transpose(self) -> "SparseArray":
        return SparseArray(self._mat.transpose())

    @property
    def T(self) -> "SparseArray":
        return self.transpose()

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape


class DenseArray(Operator):
    def __init__(self, values: np.ndarray, name: Optional[str] = None) -> None:
        super().__init__(name=name)
        self._values = values.astype(float, copy=False)

    def __repr__(self) -> str:
        return f"Wrapped numpy array of size {self._values.size}."

    def __str__(self) -> str:
        s = "Array"
        if self._name is not None:
            s += f"({self._name})"
        return s

    @property
    def size(self) -> int:
        return self._values.size

    def parse(self, mdg: pp.MixedDimensionalGrid) -> np.ndarray:
        return self._values


class TimeDependentDenseArray(DenseArray):
    def __init__(
        self,
        name: str,
        subdomains: Optional[list[pp.Grid]] = None,
        interfaces: Optional[list[pp.MortarGrid]] = None,
        previous_timestep: bool = False,
    ):
        self._name: str = name

        if subdomains is None:
            subdomains = []
        if interfaces is None:
            interfaces = []

        if len(interfaces) > 0 and len(subdomains) > 0:
            raise ValueError(
                "A time dependent array must be associated with either"
                " interfaces or subdomains, not both."
            )

        self.subdomains = subdomains
        self.interfaces = interfaces

        self._grids: Sequence[GridLike]
        self._is_interface_array: bool

        if len(interfaces) == 0:
            assert all([isinstance(sd, pp.Grid) for sd in subdomains])
            self._grids = subdomains
            self._is_interface_array = False
        else:
            assert all([isinstance(intf, pp.MortarGrid) for intf in interfaces])
            self._grids = interfaces
            self._is_interface_array = True

        self.prev_time: bool = previous_timestep

        self._set_tree()

    def previous_timestep(self) -> TimeDependentDenseArray:
        if self._is_interface_array:
            return TimeDependentDenseArray(
                self._name, interfaces=self.interfaces, previous_timestep=True
            )
        else:
            return TimeDependentDenseArray(
                self._name, subdomains=self.subdomains, previous_timestep=True
            )

    def parse(self, mdg: pp.MixedDimensionalGrid) -> np.ndarray:
        vals = []
        for g in self._grids:
            if self._is_interface_array:
                assert isinstance(g, pp.MortarGrid)
                data = mdg.interface_data(g)
            else:
                assert isinstance(g, pp.Grid)
                data = mdg.subdomain_data(g)

            if self.prev_time:
                vals.append(data[pp.TIME_STEP_SOLUTIONS][self._name][0])
            else:
                vals.append(data[pp.ITERATE_SOLUTIONS][self._name][0])

        if len(vals) > 0:
            return np.hstack((vals))
        else:
            return np.empty(0, dtype=float)

    def __repr__(self) -> str:
        s = f"Wrapped time-dependent array with name {self._name}.\n"

        if self._is_interface_array:
            s += f"Defined on {len(self._grids)} interfaces.\n"
        else:
            s += f"Defined on {len(self._grids)} subdomains.\n"

        if self.prev_time:
            s += "Evaluated at the previous time step."
        return s


class Scalar(Operator):
    def __init__(self, value: float, name: Optional[str] = None) -> None:
        super().__init__(name=name)
        self._value = float(value)

    def __repr__(self) -> str:
        return f"Wrapped scalar with value {self._value}"

    def __str__(self) -> str:
        s = "Scalar"
        if self._name is not None:
            s += f"({self._name})"
        return s

    def parse(self, mdg: pp.MixedDimensionalGrid) -> float:
        return self._value


class Variable(Operator):
    _ids = count(0)

    def __init__(
        self,
        name: str,
        ndof: dict[Literal["cells", "faces", "nodes"], int],
        domain: GridLike,
        tags: Optional[dict[str, Any]] = None,
        previous_timestep: bool = False,
        previous_iteration: bool = False,
    ) -> None:
        super().__init__(name=name)


        self.prev_time: bool = previous_timestep

        self.prev_iter: bool = previous_iteration

        self.id: int = next(Variable._ids)

        self.original_variable: Variable

        if isinstance(domain, pp.MortarGrid):
            self.interfaces = [domain]
        elif isinstance(domain, pp.Grid):
            self.subdomains = [domain]
        else:
            raise ValueError("Variable domain must be either a grid or mortar grid.")

        self._g: GridLike = domain
        self._cells: int = ndof.get("cells", 0)
        self._faces: int = ndof.get("faces", 0)
        self._nodes: int = ndof.get("nodes", 0)

        self._tags: dict[str, Any] = tags if tags is not None else {}

    @property
    def domain(self) -> GridLike:
        return self._g

    @property
    def tags(self) -> dict[str, Any]:
        return self._tags

    @property
    def size(self) -> int:
        if isinstance(self.domain, pp.MortarGrid):
            return self.domain.num_cells * self._cells
        else:
            return (
                self.domain.num_cells * self._cells
                + self.domain.num_faces * self._faces
                + self.domain.num_nodes * self._nodes
            )

    def set_name(self, name: str) -> None:
        raise RuntimeError("Cannot rename operators representing a variable.")

    def previous_timestep(self) -> Variable:
        if self.prev_time:
            return self

        ndof: dict[Literal["cells", "faces", "nodes"], int] = {
            "cells": self._cells,
            "faces": self._faces,
            "nodes": self._nodes,
        }
        new_var = Variable(self.name, ndof, self.domain, previous_timestep=True)
        new_var.original_variable = self
        return new_var

    def previous_iteration(self) -> Variable:
        ndof: dict[Literal["cells", "faces", "nodes"], int] = {
            "cells": self._cells,
            "faces": self._faces,
            "nodes": self._nodes,
        }
        new_var = Variable(self.name, ndof, self.domain, previous_iteration=True)
        new_var.original_variable = self
        return new_var

    def __repr__(self) -> str:
        s = f"Variable {self.name} with id {self.id}"
        if isinstance(self.domain, pp.MortarGrid):
            s += f" on interface {self.domain.id}\n"
        else:
            s += f" on grid {self.domain.id}\n"
        s += (
            f"Degrees of freedom: cells ({self._cells}), faces ({self._faces}), "
            f"nodes ({self._nodes})\n"
        )
        if self.prev_iter:
            s += "Evaluated at the previous iteration.\n"
        elif self.prev_time:
            s += "Evaluated at the previous time step.\n"

        return s


class MixedDimensionalVariable(Variable):
    def __init__(self, variables: list[Variable]) -> None:
        self.sub_vars = variables

        self.id = next(Variable._ids)

        self.prev_time: bool = False

        self.prev_iter: bool = False

        self.original_variable: MixedDimensionalVariable


        self._no_variables = len(variables) == 0

        if self._no_variables:
            self._name = "no_sub_variables"
        else:
            self._name = variables[0].name
            all_names = set(var.name for var in variables)
            assert len(all_names) <= 1

        self._set_tree()
        self.copy_common_sub_tags()

    def copy_common_sub_tags(self) -> None:
        self._tags = {}
        if self._no_variables:
            return
        common_tags = set(self.sub_vars[0].tags.keys())
        for var in self.sub_vars[1:]:
            common_tags.intersection_update(set(var.tags.keys()))
        for key in common_tags:
            values = set(var.tags[key] for var in self.sub_vars)
            if len(values) == 1:
                self.tags[key] = values.pop()

    @property
    def domain(self) -> list[GridLike]:
        domains = [var.domain for var in self.sub_vars]
        assert all(isinstance(d, pp.Grid) for d in domains) or all(
            isinstance(d, pp.MortarGrid) for d in domains
        )
        return domains

    @property
    def size(self) -> int:
        return sum([v.size for v in self.sub_vars])

    def previous_timestep(self) -> MixedDimensionalVariable:
        if self.prev_time:
            return self

        new_subs = [var.previous_timestep() for var in self.sub_vars]
        new_var = MixedDimensionalVariable(new_subs)
        new_var.prev_time = True
        new_var.original_variable = self
        return new_var

    def previous_iteration(self) -> MixedDimensionalVariable:
        new_subs = [var.previous_iteration() for var in self.sub_vars]
        new_var = MixedDimensionalVariable(new_subs)
        new_var.prev_iter = True
        new_var.original_variable = self
        return new_var

    def copy(self) -> "MixedDimensionalVariable":
        return copy.deepcopy(self)

    def __repr__(self) -> str:
        if self._no_variables:
            return (
                "Mixed-dimensional variable defined on an empty list of "
                "subdomains or interfaces."
            )

        s = "Mixed-dimensional"
        s += (
            f" variable with name {self.name}, id {self.id}\n"
            f"Composed of {len(self.sub_vars)} variables\n"
            f"Total size: {self.size}\n"
        )
        if self.prev_iter:
            s += "Evaluated at the previous iteration.\n"
        elif self.prev_time:
            s += "Evaluated at the previous time step.\n"

        return s


class Tree:
    def __init__(
        self,
        operation: Operator.Operations,
        children: Optional[Sequence[Union[Operator, AdArray]]] = None,
    ):
        self.op = operation

        self.children: list[Union[Operator, AdArray]] = []
        if children is not None:
            for child in children:
                self.add_child(child)

    def add_child(self, node: Union[Operator, AdArray]) -> None:
        self.children.append(node)


@overload
def _ad_wrapper(
    vals: Union[pp.number, np.ndarray],
    as_array: Literal[False],
    size: Optional[int] = None,
    name: Optional[str] = None,
) -> SparseArray:
    ...


@overload
def _ad_wrapper(
    vals: Union[pp.number, np.ndarray],
    as_array: Literal[True],
    size: Optional[int] = None,
    name: Optional[str] = None,
) -> DenseArray: ...


def _ad_wrapper(
    vals: Union[pp.number, np.ndarray],
    as_array: bool,
    size: Optional[int] = None,
    name: Optional[str] = None,
) -> DenseArray | pp.ad.SparseArray:
    if type(vals) is not np.ndarray:
        assert size is not None, "Size must be set if vals is not an array"
        value_array: np.ndarray = vals * np.ones(size)
    else:
        value_array = vals

    if as_array:
        return pp.ad.DenseArray(value_array, name)
    else:
        if size is None:
            size = value_array.size
        matrix = sps.diags(vals, shape=(size, size))
        return pp.ad.SparseArray(matrix, name)


def wrap_as_ad_array(
    vals: pp.number | np.ndarray,
    size: Optional[int] = None,
    name: Optional[str] = None,
) -> DenseArray:
    return _ad_wrapper(vals, True, size=size, name=name)




def sum_operator_list(
    operators: list[Operator],
    name: Optional[str] = None,
) -> Operator:
    result = reduce(lambda a, b: a + b, operators)

    if name is not None:
        result.set_name(name)

    return result
