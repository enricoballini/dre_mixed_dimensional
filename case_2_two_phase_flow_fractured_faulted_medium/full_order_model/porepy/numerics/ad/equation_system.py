from __future__ import annotations

from typing import Any, Literal, Optional, Sequence, Union

import numpy as np
import scipy.sparse as sps
from typing_extensions import TypeAlias

import porepy as pp

from . import _ad_utils
from .operators import MixedDimensionalVariable, Operator, Variable


__all__ = ["EquationSystem"]


DomainList: TypeAlias = "Union[list[pp.Grid], list[pp.MortarGrid]]"

VariableList: TypeAlias = (
    "Union[list[str], list[Variable], list[MixedDimensionalVariable]]"
)

EquationList: TypeAlias = "Union[list[str], list[Operator]]"

EquationRestriction: TypeAlias = "dict[Union[str, Operator], DomainList]"

GridEntity = Literal["cells", "faces", "nodes"]


class EquationSystem:
    admissible_dof_types: tuple[
        Literal["cells"], Literal["faces"], Literal["nodes"]
    ] = ("cells", "faces", "nodes")

    def __init__(self, mdg: pp.MixedDimensionalGrid) -> None:
        self.mdg: pp.MixedDimensionalGrid = mdg

        self.assembled_equation_indices: dict[str, np.ndarray] = dict()


        self._equations: dict[str, Operator] = dict()

        self._equation_image_space_composition: dict[
            str, dict[pp.GridLike, np.ndarray]
        ] = dict()

        self._equation_image_size_info: dict[str, dict[GridEntity, int]] = dict()

        self._variables: list[Variable] = list()

        self._Schur_complement: Optional[tuple] = None

        self._variable_numbers: dict[Variable, int] = dict()

        self._variable_num_dofs: np.ndarray = np.array([], dtype=int)

        self._variable_dof_type: dict[Variable, dict[GridEntity, int]] = dict()


    @property
    def equations(self) -> dict[str, Operator]:
        return self._equations

    @property
    def variables(self) -> list[Variable]:
        return self._variables

    @property
    def variable_domains(self) -> list[pp.GridLike]:
        domains = set()
        for var in self._variables:
            domains.add(var.domain)
        return list(domains)


    def md_variable(
        self, name: str, grids: Optional[DomainList] = None
    ) -> MixedDimensionalVariable:
        if grids is None:
            variables = [var for var in self._variables if var.name == name]
            heterogeneous_domain = False
            if isinstance(variables[0].domain, pp.Grid):
                heterogeneous_domain = any(
                    [isinstance(var.domain, pp.MortarGrid) for var in variables]
                )
            elif isinstance(variables[0].domain, pp.MortarGrid):
                heterogeneous_domain = any(
                    [isinstance(var.domain, pp.Grid) for var in variables]
                )
            else:
                raise ValueError("Unknown domain type for variable")
            if heterogeneous_domain:
                raise ValueError(
                    f"Variable {name} is defined on multiple domain types."
                )
        else:
            variables = [
                var
                for var in self._variables
                if var.name == name and var.domain in grids
            ]
        return MixedDimensionalVariable(variables)

    def create_variables(
        self,
        name: str,
        dof_info: Optional[dict[GridEntity, int]] = None,
        subdomains: Optional[list[pp.Grid]] = None,
        interfaces: Optional[list[pp.MortarGrid]] = None,
        tags: Optional[dict[str, Any]] = None,
    ) -> MixedDimensionalVariable:
        if dof_info is None:
            dof_info = {"cells": 1}

        requested_type = set(dof_info.keys())
        if not requested_type.issubset(set(self.admissible_dof_types)):
            non_admissible = requested_type.difference(self.admissible_dof_types)
            raise ValueError(f"Non-admissible DOF types {non_admissible} requested.")

        if subdomains is None and interfaces is None:
            raise ValueError(
                "Cannot create variable not defined on any subdomain or interface."
            )

        variables = []

        assert subdomains is not None or interfaces is not None
        grids: Sequence[pp.GridLike] = subdomains if subdomains else interfaces

        for var in self.variables:
            if var.name == name and var.domain in grids:
                raise KeyError(f"Variable {name} already defined on {var.domain}.")

        if grids:
            for grid in grids:
                if subdomains:
                    assert isinstance(grid, pp.Grid)
                    data = self.mdg.subdomain_data(grid)
                else:
                    assert isinstance(grid, pp.MortarGrid)
                    data = self.mdg.interface_data(grid)

                if pp.TIME_STEP_SOLUTIONS not in data:
                    data[pp.TIME_STEP_SOLUTIONS] = {}

                if name not in data[pp.TIME_STEP_SOLUTIONS]:
                    data[pp.TIME_STEP_SOLUTIONS][name] = {}

                if pp.ITERATE_SOLUTIONS not in data:
                    data[pp.ITERATE_SOLUTIONS] = {}

                if name not in data[pp.ITERATE_SOLUTIONS]:
                    data[pp.ITERATE_SOLUTIONS][name] = {}

                new_variable = Variable(name, dof_info, domain=grid, tags=tags)

                variables.append(new_variable)
                self._variables.append(new_variable)

                self._variable_dof_type[new_variable] = dof_info
                self._append_dofs(new_variable)

        merged_variable = MixedDimensionalVariable(variables)

        return merged_variable


    def get_variables(
        self,
        variables: Optional[VariableList] = None,
        grids: Optional[list[pp.GridLike]] = None,
        tag_name: Optional[str] = None,
        tag_value: Optional[Any] = None,
    ) -> list[Variable]:
        if (
            variables is None
            and grids is None
            and tag_name is None
            and tag_value is None
        ):
            return self._variables

        if variables is None:
            variables = self._variables
        if grids is None:
            grids = self.variable_domains

        filtered_variables = []
        variables = self._parse_variable_type(variables)
        for var in variables:
            if var.domain in grids:
                if tag_name is None:
                    filtered_variables.append(var)
                elif tag_name in var.tags:
                    if tag_value is None or var.tags[tag_name] == tag_value:
                        filtered_variables.append(var)

        return filtered_variables

    def get_variable_values(
        self,
        variables: Optional[VariableList] = None,
        time_step_index: Optional[int] = None,
        iterate_index: Optional[int] = None,
    ) -> np.ndarray:
        if time_step_index is None and iterate_index is None:
            raise ValueError(
                "Either time_step_index or iterate_index needs to be different from"
                " None"
            )

        if time_step_index is not None and iterate_index is not None:
            raise ValueError(
                "Only one of time_step_index or iterate_index should be assigned a"
                " value."
            )

        variables = self._parse_variable_type(variables)
        values = []

        for variable in self._variable_numbers:
            if variable in variables:
                name = variable.name
                grid = variable.domain
                if isinstance(grid, pp.Grid):
                    data = self.mdg.subdomain_data(grid)
                elif isinstance(grid, pp.MortarGrid):
                    data = self.mdg.interface_data(grid)
                try:
                    if iterate_index is not None:
                        values.append(
                            data[pp.ITERATE_SOLUTIONS][name][iterate_index].copy()
                        )

                    elif time_step_index is not None:
                        values.append(
                            data[pp.TIME_STEP_SOLUTIONS][name][time_step_index].copy()
                        )

                except KeyError:
                    raise KeyError(
                        f"No values stored for variable {name} on grid {grid}."
                    )

        if values:
            return np.concatenate(values)
        else:
            return np.array([])

    def set_variable_values(
        self,
        values: np.ndarray,
        variables: Optional[VariableList] = None,
        time_step_index: Optional[int] = None,
        iterate_index: Optional[int] = None,
        additive: bool = False,
    ) -> None:
        if time_step_index is None and iterate_index is None:
            raise ValueError(
                "At least one of time_step_index and iterate_index needs to be "
                "different from None."
            )

        dof_start = 0
        dof_end = 0
        variables = self._parse_variable_type(variables)
        for variable, variable_number in self._variable_numbers.items():
            if variable in variables:
                name = variable.name
                grid = variable.domain

                data = self._get_data(grid=grid)

                num_dofs = int(self._variable_num_dofs[variable_number])
                dof_end = dof_start + num_dofs
                local_vec = values[dof_start:dof_end]

                if additive:
                    if iterate_index is not None:
                        data[pp.ITERATE_SOLUTIONS][name][iterate_index] += local_vec

                    if time_step_index is not None:
                        data[pp.TIME_STEP_SOLUTIONS][name][time_step_index] += local_vec

                else:
                    if iterate_index is not None:
                        data[pp.ITERATE_SOLUTIONS][name][
                            iterate_index
                        ] = local_vec.copy()

                    if time_step_index is not None:
                        data[pp.TIME_STEP_SOLUTIONS][name][
                            time_step_index
                        ] = local_vec.copy()


                dof_start = dof_end

        assert dof_end == values.size

    def shift_time_step_values(
        self,
        variables: Optional[VariableList] = None,
    ) -> None:
        self._shift_variable_values(
            location=pp.TIME_STEP_SOLUTIONS, variables=variables
        )

    def shift_iterate_values(
        self,
        variables: Optional[VariableList] = None,
    ) -> None:
        self._shift_variable_values(location=pp.ITERATE_SOLUTIONS, variables=variables)

    def _shift_variable_values(
        self,
        location: str,
        variables: Optional[VariableList] = None,
    ) -> None:
        variables = self._parse_variable_type(variables)
        for variable, _ in self._variable_numbers.items():
            if variable in variables:
                name = variable.name
                grid = variable.domain
                data = self._get_data(grid=grid)

                num_stored = len(data[location][name])
                for i in range(num_stored - 1, 0, -1):
                    data[location][name][i] = data[location][name][i - 1].copy()

    def _get_data(
        self,
        grid: pp.GridLike,
    ) -> dict:
        if isinstance(grid, pp.Grid):
            data = self.mdg.subdomain_data(sd=grid)
        elif isinstance(grid, pp.MortarGrid):
            data = self.mdg.interface_data(intf=grid)
        return data


    def _append_dofs(self, variable: pp.ad.Variable) -> None:
        last_variable_number: int = len(self._variable_numbers)

        assert variable not in self._variable_numbers


        local_dofs = self._variable_dof_type[variable]
        num_dofs = variable.domain.num_cells * local_dofs.get("cells", 0)

        if isinstance(variable.domain, pp.Grid):
            num_dofs += variable.domain.num_faces * local_dofs.get(
                "faces", 0
            ) + variable.domain.num_nodes * local_dofs.get("nodes", 0)

        self._variable_numbers.update({variable: last_variable_number})
        self._variable_num_dofs = np.concatenate(
            [self._variable_num_dofs, np.array([num_dofs], dtype=int)]
        )

        self._cluster_dofs_gridwise()

    def _cluster_dofs_gridwise(self) -> None:
        new_variable_counter: int = 0
        new_variable_numbers: dict[Variable, int] = dict()
        new_block_dofs: list[int] = list()

        for variable in self._variables:
            if variable in self._variable_numbers:
                local_dofs: int = self._variable_num_dofs[
                    self._variable_numbers[variable]
                ]

                new_block_dofs.append(local_dofs)
                new_variable_numbers.update({variable: new_variable_counter})
                new_variable_counter += 1

        self._variable_num_dofs = np.array(new_block_dofs, dtype=int)
        self._variable_numbers = new_variable_numbers

    def _parse_variable_type(self, variables: Optional[VariableList]) -> list[Variable]:
        if variables is None:
            return self.get_variables()
        parsed_variables = []
        assert isinstance(variables, list)
        for variable in variables:
            if isinstance(variable, MixedDimensionalVariable):
                parsed_variables += variable.sub_vars
            elif isinstance(variable, Variable):
                parsed_variables.append(variable)
            elif isinstance(variable, str):
                vars = [var for var in self._variables if var.name == variable]
                parsed_variables += vars
            else:
                raise ValueError(
                    "Variable type must be a string or a Variable, not {}".format(
                        type(variable)
                    )
                )
        return parsed_variables


    def num_dofs(self) -> int:
        return int(sum(self._variable_num_dofs))

    def projection_to(self, variables: Optional[VariableList] = None) -> sps.csr_matrix:
        num_dofs = self.num_dofs()
        if variables:
            indices = np.sort(self.dofs_of(variables))
            if len(indices) == 0:
                return sps.csr_matrix((0, num_dofs))
            else:
                subspace_size = indices.size
                return sps.coo_matrix(
                    (np.ones(subspace_size), (np.arange(subspace_size), indices)),
                    shape=(subspace_size, num_dofs),
                ).tocsr()
        else:
            return sps.csr_matrix((0, num_dofs))

    def dofs_of(self, variables: VariableList) -> np.ndarray:
        variables = self._parse_variable_type(variables)
        global_variable_dofs = np.hstack((0, np.cumsum(self._variable_num_dofs)))

        indices = list()
        for variable in variables:
            var_number = self._variable_numbers[variable]
            var_indices = np.arange(
                global_variable_dofs[var_number],
                global_variable_dofs[var_number + 1],
                dtype=int,
            )
            indices.append(var_indices)

        if len(indices) > 0:
            return np.concatenate(indices, dtype=int)
        else:
            return np.array([], dtype=int)



    def set_equation(
        self,
        equation: Operator,
        grids: DomainList,
        equations_per_grid_entity: dict[GridEntity, int],
    ) -> None:
        grids = grids[:]
        image_info: dict[pp.GridLike, np.ndarray] = dict()
        total_num_equ = 0

        name = equation.name
        if name in self._equations:
            raise ValueError(
                "The name of the equation operator is already used by another equation:"
                f"\n{self._equations[name]}"
                "\n\nMake sure your equations are uniquely named."
            )

        if not grids:
            self._equation_image_space_composition.update({name: image_info})
            self._equation_image_size_info.update({name: equations_per_grid_entity})
            self._equations.update({name: equation})
            return


        all_subdomains = all([isinstance(g, pp.Grid) for g in grids])
        all_interfaces = all([isinstance(g, pp.MortarGrid) for g in grids])

        if not all_interfaces + all_subdomains <= 1:
            raise AssertionError(
                "An equation should not be defined on both subdomains and interfaces."
            )

        for sd in self.mdg.subdomains():
            if sd in grids:
                num_equ_per_grid = int(
                    sd.num_cells * equations_per_grid_entity.get("cells", 0)
                    + sd.num_nodes * equations_per_grid_entity.get("nodes", 0)
                    + sd.num_faces * equations_per_grid_entity.get("faces", 0)
                )
                block_idx = np.arange(num_equ_per_grid, dtype=int) + total_num_equ
                total_num_equ += num_equ_per_grid
                image_info.update({sd: block_idx})
                grids.remove(sd)

        for intf in self.mdg.interfaces():
            if intf in grids:
                num_equ_per_grid = int(
                    intf.num_cells * equations_per_grid_entity.get("cells", 0)
                )
                block_idx = np.arange(num_equ_per_grid, dtype=int) + total_num_equ
                total_num_equ += num_equ_per_grid
                image_info.update({intf: block_idx})
                grids.remove(intf)

        assert len(grids) == 0

        self._equation_image_space_composition.update({name: image_info})
        self._equation_image_size_info.update({name: equations_per_grid_entity})
        self._equations.update({name: equation})



    @staticmethod
    def _recursive_discretization_search(operator: Operator, discr: list) -> list:
        if len(operator.tree.children) > 0:
            for child in operator.tree.children:


                discr += EquationSystem._recursive_discretization_search(child, list())

        if isinstance(operator, _ad_utils.MergedOperator):
            discr.append(operator)

        return discr

    def _parse_equations(
        self, equations: Optional[EquationList | EquationRestriction] = None
    ) -> dict[str, None | np.ndarray]:
        if equations is None:
            return dict((name, None) for name in self._equations)

        requested_row_blocks = dict()
        restricted_equations = dict()


        for equation in equations:
            if isinstance(equations, dict):
                block = self._parse_single_equation({equation: equations[equation]})
                restricted_equations.update(block)
            else:
                block = self._parse_single_equation(equation)
                requested_row_blocks.update(block)

        requested_row_blocks.update(restricted_equations)

        ordered_blocks = dict()
        for equation in self._equations:
            if equation in requested_row_blocks:
                ordered_blocks.update({equation: requested_row_blocks[equation]})

        return ordered_blocks

    def _parse_single_equation(
        self, equation: str | Operator | EquationRestriction
    ) -> dict[str, None | np.ndarray]:

        if isinstance(equation, str):
            if equation not in self._equations:
                raise ValueError(f"Unknown equation name {equation}.")
            return {equation: None}

        elif isinstance(equation, Operator):
            if equation.name not in self._equations:
                raise ValueError(f"Unknown equation operator {equation}.")
            return {equation.name: None}

        elif isinstance(equation, dict):
            block: dict[str, None | np.ndarray] = dict()
            for equ, grids in equation.items():

                if isinstance(equ, Operator):
                    name = equ.name
                    if name not in self._equations:
                        raise ValueError(f"Unknown equation name {equation}.")
                elif isinstance(equ, str):
                    name = equ
                    if name not in self._equations:
                        raise ValueError(f"Unknown equation operator {equation}.")
                else:
                    raise TypeError(
                        f"Item ({type(equ)}, {type(grids)}) not parsable as equation."
                    )

                img_info = self._equation_image_space_composition[name]

                unknown_grids = set(grids).difference(set(img_info.keys()))
                if len(unknown_grids) > 0:
                    raise ValueError(
                        f"Equation {name} not defined on grids {unknown_grids}"
                    )

                block_idx: list[np.ndarray] = list()

                for grid in img_info:
                    if grid in grids:
                        block_idx.append(img_info[grid])

                if len(block_idx) > 0:
                    block.update({name: np.concatenate(block_idx, dtype=int)})
                else:
                    block.update({name: np.array([], dtype=int)})
            return block
        else:
            raise TypeError(f"Type {type(equation)} not parsable as an equation.")


    def discretize(
        self, equations: Optional[EquationList | EquationRestriction] = None
    ) -> None:
        equation_names = list(self._parse_equations(equations).keys())


        discr: list = []
        for name in equation_names:
            eqn = self._equations[name]
            discr += self._recursive_discretization_search(eqn, list())

        unique_discr = _ad_utils.uniquify_discretization_list(discr)
        _ad_utils.discretize_from_list(unique_discr, self.mdg)


    def assemble(
        self,
        state: Optional[np.ndarray] = None,
    ) -> tuple[sps.spmatrix, np.ndarray]:
        return self.assemble_subsystem(state=state)

    def assemble_subsystem(
        self,
        equations: Optional[EquationList | EquationRestriction] = None,
        variables: Optional[VariableList] = None,
        state: Optional[np.ndarray] = None,
    ) -> tuple[sps.spmatrix, np.ndarray]:

        if variables is None:
            variables = self._variables

        equ_blocks: dict[str, np.ndarray | None] = self._parse_equations(equations)

        mat: list[sps.spmatrix] = []
        rhs: list[np.ndarray] = []

        ind_start = 0
        self.assembled_equation_indices = dict()

        for equ_name, rows in equ_blocks.items():
            eq = self._equations[equ_name]


            ad = eq.evaluate(self, state)

            if rows is not None:
                mat.append(ad.jac.tocsr()[rows])
                rhs.append(ad.val[rows])
                block_length = len(rhs[-1])
            else:
                mat.append(ad.jac)
                rhs.append(ad.val)
                block_length = len(ad.val)


            block_indices = np.arange(block_length) + ind_start

            self.assembled_equation_indices.update({equ_name: block_indices})

            if block_length > 0:
                ind_start = block_indices[-1] + 1
        if len(mat) > 0:
            A = sps.vstack(mat, format="csr")
            rhs_cat = np.concatenate(rhs)
        else:
            A = sps.csr_matrix((0, self.num_dofs()))
            rhs_cat = np.empty(0)

        column_projection = self.projection_to(variables).transpose()
        return A * column_projection, -rhs_cat




    def __repr__(self) -> str:
        s = (
            "EquationSystem for mixed-dimensional grid with "
            f"{self.mdg.num_subdomains()} subdomains "
            f"and {self.mdg.num_interfaces()}"
            " interfaces.\n"
        )
        all_variables = set([var.name for var in self.variables])
        s += "Variables present on at least one grid or interface:\n\t"
        s += ", ".join(all_variables) + "\n"

        if self._equations is not None:
            eq_names = [name for name in self._equations]
            s += f"In total {len(self._equations)} equations, with names: \n\t"
            s += ", ".join(eq_names)

        return s

    def __str__(self) -> str:
        s = (
            "EquationSystem for mixed-dimensional grid with "
            f"{self.mdg.num_subdomains()} subdomains "
            f"and {self.mdg.num_interfaces()}"
            " interfaces.\n"
        )

        all_variables: set[str] = set([var.name for var in self.variables])
        variable_grid: dict[str, list[pp.GridLike]] = {var: [] for var in all_variables}
        for var in self.variables:
            variable_grid[var.name].append(var.domain)

        s += (
            f"There are in total {len(all_variables)} variables,"
            + " distributed as follows:\n"
        )

        for var_name, grids in variable_grid.items():
            s += "\t" + f"{var_name} is present on"
            if isinstance(grids[0], pp.Grid):
                assert all([isinstance(g, pp.Grid) for g in grids])
                sorted_grids = self.mdg.sort_subdomains(grids)
                s += " subdomains with id: " + ", ".join(
                    [str(g.id) for g in sorted_grids]
                )
            else:
                assert all([isinstance(g, pp.MortarGrid) for g in grids])
                sorted_grids = self.mdg.sort_interfaces(grids)
                s += " interfaces with id: " + ", ".join(
                    [str(g.id) for g in sorted_grids]
                )

        s += "\n"
        if self._equations is not None:
            eq_names = [name for name in self._equations]
            s += f"In total {len(self._equations)} equations, with names: \n\t"
            s += "\n\t".join(eq_names) + "\n"

        return s


