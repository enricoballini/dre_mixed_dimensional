from __future__ import annotations

from typing import Optional, Union

import numpy as np
from numpy.typing import ArrayLike


__all__ = ["TimeManager"]


class TimeManager:
    def __init__(
        self,
        schedule: ArrayLike,
        dt_init: Union[int, float],
        constant_dt: bool = False,
        dt_min_max: Optional[tuple[Union[int, float], Union[int, float]]] = None,
        iter_max: int = 15,
        iter_optimal_range: tuple[int, int] = (4, 7),
        iter_relax_factors: tuple[float, float] = (0.7, 1.3),
        recomp_factor: float = 0.5,
        recomp_max: int = 10,
        print_info: bool = False,
        folder_name: str = "visualization",
    ) -> None:
        schedule = np.array(schedule)
        if np.size(schedule) < 2:
            raise ValueError("Expected schedule with at least two elements.")
        elif any(time < 0 for time in schedule):
            raise ValueError("Encountered at least one negative time in schedule.")
        elif not self._is_strictly_increasing(schedule):
            raise ValueError("Schedule must contain strictly increasing times.")

        if dt_init <= 0:
            raise ValueError("Initial time step must be positive.")
        elif dt_init > schedule[-1]:
            raise ValueError(
                "Initial time step cannot be larger than final simulation time."
            )

        dt_min_max_passed = dt_min_max
        if dt_min_max is None:
            dt_min_max = (0.001 * schedule[-1], 0.1 * schedule[-1])


        if not constant_dt:
            msg_dtmin = "Initial time step cannot be smaller than minimum time step. "
            msg_dtmax = "Initial time step cannot be larger than maximum time step. "
            msg_unset = (
                "This error was raised since `dt_min_max` was not set on "
                "initialization. Thus, values of dt_min and dt_max were assigned "
                "based on the final simulation time. If you still want to use this "
                "initial time step, consider passing `dt_min_max` explicitly."
            )

            if dt_init < dt_min_max[0]:
                if dt_min_max_passed is not None:
                    raise ValueError(msg_dtmin)
                else:
                    raise ValueError(msg_dtmin + msg_unset)

            if dt_init > dt_min_max[1]:
                if dt_min_max_passed is not None:
                    raise ValueError(msg_dtmax)
                else:
                    raise ValueError(msg_dtmax + msg_unset)


            if iter_max <= 0:
                raise ValueError("Maximum number of iterations must be positive.")

            if iter_optimal_range[0] > iter_optimal_range[1]:
                msg = (
                    f"Lower endpoint '{iter_optimal_range[0]}' of optimal iteration "
                    "range cannot be larger than upper endpoint "
                    f"'{iter_optimal_range[1]}'."
                )
                raise ValueError(msg)
            elif iter_optimal_range[1] > iter_max:
                msg = (
                    f"Upper endpoint '{iter_optimal_range[1]}' of optimal iteration "
                    "range cannot be larger than maximum number of iterations "
                    f"'{iter_max}'."
                )
                raise ValueError(msg)
            elif iter_optimal_range[0] < 0:
                msg = (
                    f"Lower endpoint '{iter_optimal_range[0]}' of optimal iteration "
                    "range cannot be negative."
                )
                raise ValueError(msg)

            if iter_relax_factors[0] >= 1:
                raise ValueError("Expected under-relaxation factor < 1.")
            elif iter_relax_factors[1] <= 1:
                raise ValueError("Expected over-relaxation factor > 1.")

            msg_dtmin_over = "Encountered dt_min * over_relax_factor > dt_max. "
            msg_dtmax_under = "Encountered dt_max * under_relax_factor < dt_min. "
            msg_osc = (
                "The algorithm will behave erratically for such a combination of "
                "parameters. See documentation of `dt_min_max` or `iter_relax_factors`."
            )
            if dt_min_max[0] * iter_relax_factors[1] > dt_min_max[1]:
                raise ValueError(msg_dtmin_over + msg_osc)
            elif dt_min_max[1] * iter_relax_factors[0] < dt_min_max[0]:
                raise ValueError(msg_dtmax_under + msg_osc)

            if recomp_factor >= 1:
                raise ValueError("Expected recomputation factor < 1.")

            if recomp_max <= 0:
                raise ValueError("Number of recomputation attempts must be > 0.")

        else:
            sim_times = np.arange(schedule[0], schedule[-1] + dt_init, dt_init)
            compat_rtol = 1e-7
            compat_atol = 1e-9
            is_compatible = self.is_schedule_in_simulated_times(
                schedule, sim_times, rtol=compat_rtol, atol=compat_atol
            )
            if not is_compatible:
                msg = (
                    "Mismatch between the time step and scheduled time. Make sure the"
                    " two are compatible, or consider adjusting the tolerances of the"
                    " sanity check."
                )
                raise ValueError(msg)

        self.schedule = schedule
        self.time_init = schedule[0]
        self.time_final = schedule[-1]

        self.dt_init = dt_init

        self.dt_min_max = dt_min_max

        self.iter_max = iter_max

        self.iter_optimal_range = iter_optimal_range

        self.iter_relax_factors = iter_relax_factors

        self.recomp_factor = recomp_factor

        self.recomp_max = recomp_max

        self.is_constant = constant_dt

        self.time: Union[int, float] = self.time_init

        self.dt: Union[int, float] = self.dt_init

        self.time_index: int = 0

        self._recomp_num: int = 0

        self._scheduled_idx: int = 1

        self._print_info: bool = print_info

        self._recomp_sol: bool = False
        self._iters: Union[int, None] = None

        self.folder_name = folder_name

    def __repr__(self) -> str:
        s = "Time-stepping control object with attributes:\n"
        s += "Initial and final simulation time = "
        s += f"({self.time_init}, {self.time_final})\n"
        s += f"Initial time step = {self.dt_init}\n"
        s += f"Minimum and maximum time steps = {self.dt_min_max}\n"
        s += f"Optimal iteration range = {self.iter_optimal_range}\n"
        s += f"Relaxation factors = {self.iter_relax_factors}\n"
        s += f"Recomputation factor = {self.recomp_factor}\n"
        s += f"Maximum recomputation attempts = {self.recomp_max}\n"
        s += f"Current time step and time are {self.dt} and {self.time}."

        return s


    def increase_time(self) -> None:
        self.time += self.dt

    def increase_time_index(self) -> None:
        self.time_index += 1






    @staticmethod
    def _is_strictly_increasing(check_array: np.ndarray) -> bool:
        return all(a < b for a, b in zip(check_array, check_array[1:]))

    @staticmethod
    def is_schedule_in_simulated_times(
        schedule: np.ndarray,
        sim_times: np.ndarray,
        rtol: float = 1e-05,
        atol: float = 1e-08,
    ) -> bool:
        ss = np.searchsorted(schedule[1:-1], sim_times, side="left")
        in1d = np.isclose(schedule[ss], sim_times, rtol=rtol, atol=atol) | np.isclose(
            schedule[ss + 1], sim_times, rtol=rtol, atol=atol
        )
        return schedule.size == np.sum(in1d)



