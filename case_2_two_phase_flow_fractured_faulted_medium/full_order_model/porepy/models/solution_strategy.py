from __future__ import annotations

import abc
import logging
import time
from pathlib import Path
from typing import Any, Callable, Optional



import numpy as np
import scipy.sparse as sps

import porepy as pp

logger = logging.getLogger(__name__)


class SolutionStrategy(abc.ABC):
    nd: int
    set_geometry: Callable[[], None]
    initialize_data_saving: Callable[[], None]
    save_data_time_step: Callable[[], None]
    create_variables: Callable[[], None]
    set_equations: Callable[[], None]
    load_data_from_vtu: Callable[[Path, int, Optional[Path]], None]
    load_data_from_pvd: Callable[[Path, bool, Optional[Path]], None]

    def __init__(self, params: Optional[dict] = None):
        if params is None:
            params = {}

        default_params = {
            "folder_name": "visualization",
            "file_name": "data",
            "linear_solver": "scipy_sparse",
        }

        default_params.update(params)

        self.params = default_params

        self.convergence_status: bool = False

        self._nonlinear_iteration: int = 0

        self.equation_system: pp.ad.EquationSystem
        self.mdg: pp.MixedDimensionalGrid
        self.domain: pp.Domain
        self.linear_system: tuple[sps.spmatrix, np.ndarray]
        self._nonlinear_discretizations: list[pp.ad._ad_utils.MergedOperator] = []
        self.exporter: pp.Exporter

        self.units: pp.Units = params.get("units", pp.Units())

        self.fluid: pp.FluidConstants

        self.solid: pp.SolidConstants

        self.time_manager = params.get(
            "time_manager",
            pp.TimeManager(schedule=[0, 1], dt_init=1, constant_dt=True),
        )

        self.restart_options: dict = params.get(
            "restart_options",
            {
                "restart": False,
                "pvd_file": None,
                "is_mdg_pvd": False,
                "vtu_files": None,
                "times_file": None,
                "time_index": -1,
            },
        )

    def prepare_simulation(self) -> None:
        self.set_materials()


        self.set_geometry()


        self.initialize_data_saving()

        self.set_equation_system_manager()

        self.create_variables()
        self.initial_condition()
        self.reset_state_from_file()
        self.set_equations()


        self.set_discretization_parameters()
        self.discretize()


        self._initialize_linear_solver()
        self.set_nonlinear_discretizations()

        self.save_data_time_step()

    def set_equation_system_manager(self) -> None:
        if not hasattr(self, "equation_system"):
            self.equation_system = pp.ad.EquationSystem(self.mdg)

    def set_discretization_parameters(self) -> None:
        pass

    def initial_condition(self) -> None:
        val = np.zeros(self.equation_system.num_dofs())
        for time_step_index in self.time_step_indices:
            self.equation_system.set_variable_values(
                val,
                time_step_index=time_step_index,
            )

        for iterate_index in self.iterate_indices:
            self.equation_system.set_variable_values(val, iterate_index=iterate_index)

    @property
    def time_step_indices(self) -> np.ndarray:
        return np.array([0])

    @property
    def iterate_indices(self) -> np.ndarray:
        return np.array([0])

    def reset_state_from_file(self) -> None:
        if self.restart_options.get("restart", False):
            if self.restart_options.get("pvd_file", None) is not None:
                pvd_file = self.restart_options["pvd_file"]
                is_mdg_pvd = self.restart_options.get("is_mdg_pvd", False)
                times_file = self.restart_options.get("times_file", None)
                self.load_data_from_pvd(
                    pvd_file,
                    is_mdg_pvd,
                    times_file,
                )
            else:
                vtu_files = self.restart_options["vtu_files"]
                time_index = self.restart_options.get("time_index", -1)
                times_file = self.restart_options.get("times_file", None)
                self.load_data_from_vtu(
                    vtu_files,
                    time_index,
                    times_file,
                )
            vals = self.equation_system.get_variable_values(time_step_index=0)
            self.equation_system.set_variable_values(
                vals, iterate_index=0, time_step_index=0
            )

    def set_materials(self):
        constants = {}

        constants.update(self.params.get("material_constants", {}))
        if "fluid" not in constants:
            constants["fluid"] = pp.FluidConstants()
        if "solid" not in constants:
            constants["solid"] = pp.SolidConstants()

        for name, const in constants.items():
            assert isinstance(const, pp.models.material_constants.MaterialConstants)
            const.set_units(self.units)
            setattr(self, name, const)

    def discretize(self) -> None:
        tic = time.time()
        self.equation_system.discretize()
        logger.info("Discretized in {} seconds".format(time.time() - tic))

    def rediscretize(self) -> None:
        tic = time.time()
        unique_discr = pp.ad._ad_utils.uniquify_discretization_list(
            self.nonlinear_discretizations
        )
        pp.ad._ad_utils.discretize_from_list(unique_discr, self.mdg)
        logger.info(
            "Re-discretized nonlinear terms in {} seconds".format(time.time() - tic)
        )

    @property
    def nonlinear_discretizations(self) -> list[pp.ad._ad_utils.MergedOperator]:
        return self._nonlinear_discretizations

    def add_nonlinear_discretization(
        self, discretization: pp.ad._ad_utils.MergedOperator
    ) -> None:
        if discretization not in self._nonlinear_discretizations:
            self._nonlinear_discretizations.append(discretization)

    def set_nonlinear_discretizations(self) -> None:
        pass

    def before_nonlinear_loop(self) -> None:
        self._nonlinear_iteration = 0

    def before_nonlinear_iteration(self) -> None:
        self.set_discretization_parameters()
        self.rediscretize()

    def after_nonlinear_iteration(self, solution_vector: np.ndarray) -> None:
        self._nonlinear_iteration += 1
        self.equation_system.shift_iterate_values()
        self.equation_system.set_variable_values(
            values=solution_vector, additive=True, iterate_index=0
        )

    def after_nonlinear_convergence(
        self, solution: np.ndarray, errors: float, iteration_counter: int
    ) -> None:
        solution = self.equation_system.get_variable_values(iterate_index=0)
        self.equation_system.shift_time_step_values()
        self.equation_system.set_variable_values(
            values=solution, time_step_index=0, additive=False
        )
        self.convergence_status = True
        self.save_data_time_step()

    def after_nonlinear_failure(
        self, solution: np.ndarray, errors: float, iteration_counter: int
    ) -> None:
        if self._is_nonlinear_problem():
            raise ValueError("Nonlinear iterations did not converge.")
        else:
            raise ValueError("Tried solving singular matrix for the linear problem.")


    def check_convergence(
        self,
        solution: np.ndarray,
        prev_solution: np.ndarray,
        init_solution: np.ndarray,
        nl_params: dict[str, Any],
    ) -> tuple[float, bool, bool]:

        if not self._is_nonlinear_problem():
            diverged = bool(np.any(np.isnan(solution)))
            converged: bool = not diverged
            error: float = np.nan if diverged else 0.0
            return error, converged, diverged
        else:
            if np.any(np.isnan(solution)):
                return np.nan, False, True
            error = float(np.linalg.norm(solution)) / np.sqrt(solution.size)

            _, b = self.linear_system
            err_res = np.linalg.norm(b)
            max_res = np.max(b)

            logger.info(f"Normalized residual norm: {error:.2e}")
            converged = error < nl_params["nl_convergence_tol"]
            diverged = error > nl_params["nl_divergence_tol"]

            return error, converged, diverged

    def _initialize_linear_solver(self) -> None:
        solver = self.params["linear_solver"]
        self.linear_solver = solver

        if solver != "scipy_sparse":
            raise ValueError(f"Unknown linear solver {solver}")

    def assemble_linear_system(self) -> None:
        self.linear_system = self.equation_system.assemble()

    def solve_linear_system(self) -> np.ndarray:
        A, b = self.linear_system

        t_0 = time.time()
        logger.debug(f"Max element in A {np.max(np.abs(A)):.2e}")
        logger.debug(
            f"""Max {np.max(np.sum(np.abs(A), axis=1)):.2e} and min
            {np.min(np.sum(np.abs(A), axis=1)):.2e} A sum."""
        )

        solver = self.linear_solver

        x = sps.linalg.spsolve(A, b)
        logger.debug(f"Solved linear system in {t_0-time.time():.2e} seconds.")

        return np.atleast_1d(x)

    def _is_nonlinear_problem(self) -> bool:
        return True


