from __future__ import annotations

from typing import Callable, Sequence, Union

import porepy as pp



class BalanceEquation:
    nd: int
    wrap_grid_attribute: Callable[[Sequence[pp.GridLike], str, int], pp.ad.DenseArray]
    specific_volume: Callable[
        [Union[list[pp.Grid], list[pp.MortarGrid]]], pp.ad.Operator
    ]

    basis: Callable[[Sequence[pp.GridLike], int], list[pp.ad.SparseArray]]
    time_manager: pp.TimeManager


    def volume_integral(
        self,
        integrand: pp.ad.Operator,
        grids: Union[list[pp.Grid], list[pp.MortarGrid]],
        dim: int,
    ) -> pp.ad.Operator:

        assert all(isinstance(g, pp.MortarGrid) for g in grids) or all(
            isinstance(g, pp.Grid) for g in grids
        ), "Grids must be either all subdomains or all interfaces."

        cell_volumes = self.wrap_grid_attribute(
            grids, "cell_volumes", dim=1
        )

        if dim == 1:
            return cell_volumes * self.specific_volume(grids) * integrand

        else:
            basis: list[pp.ad.SparseArray] = self.basis(
                grids, dim=dim
            )
            volumes_nd = pp.ad.sum_operator_list(
                [e @ (cell_volumes * self.specific_volume(grids)) for e in basis]
            )

            return volumes_nd * integrand


class VariableMixin:
    pass
