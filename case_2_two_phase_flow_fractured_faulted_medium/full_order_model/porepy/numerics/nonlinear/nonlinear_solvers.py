import logging

import numpy as np

import time

logger = logging.getLogger(__name__)


class NewtonSolver:
    def __init__(self, params=None):
        if params is None:
            params = {}

        default_options = {
            "max_iterations": 10,
            "nl_convergence_tol": 1e-10,
            "nl_divergence_tol": 1e5,
        }
        default_options.update(params)
        self.params = default_options

    def solve(self, model):
        model.before_nonlinear_loop()

        iteration_counter = 0

        is_converged = False
        is_diverged = False
        prev_sol = model.equation_system.get_variable_values(time_step_index=0)

        init_sol = prev_sol
        errors = []
        error_norm = 1

        while (
            iteration_counter <= self.params["max_iterations"]
            and not is_converged
            and not is_diverged
        ):

            logger.info(
                "Newton iteration number {} of {}".format(
                    iteration_counter, self.params["max_iterations"]
                )
            )

            t = time.time()
            model.before_nonlinear_iteration()

            sol = self.iteration(model)

            model.after_nonlinear_iteration(sol)

            error_norm, is_converged, is_diverged = model.check_convergence(
                sol, prev_sol, init_sol, self.params
            )

            prev_sol = sol
            errors.append(error_norm)

            if is_diverged:
                model.after_nonlinear_failure(sol, errors, iteration_counter)
            elif is_converged:
                saturation_max = np.max(
                    np.abs(
                        model.mixture.get_phase(0)
                        .saturation_operator(model.mdg.subdomains())
                        .evaluate(model.equation_system)
                        .val
                    )
                )
                eps = 1e-5
                if saturation_max > 1.0 + eps:
                    is_converged = False
                    is_diverged = True
                    model.after_nonlinear_failure(sol, errors, iteration_counter)

                else:
                    model.after_nonlinear_convergence(sol, errors, iteration_counter)

            iteration_counter += 1

        if (
            not is_converged and not is_diverged
        ):
            model.after_nonlinear_failure(sol, errors, iteration_counter)

        return error_norm, is_converged, iteration_counter

    def iteration(self, model) -> np.ndarray:
        t = time.time()
        model.assemble_linear_system()

        sol = model.solve_linear_system()

        return sol
