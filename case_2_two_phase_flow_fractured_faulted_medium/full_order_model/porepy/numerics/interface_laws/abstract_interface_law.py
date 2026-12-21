import abc
from typing import Dict, Tuple

import numpy as np

import porepy as pp


class AbstractInterfaceLaw(abc.ABC):
    def __init__(self, keyword: str) -> None:
        self.keyword = keyword
        self.intf_coupling_via_high_dim = False
        self.intf_coupling_via_low_dim = False



    @abc.abstractmethod
    def ndof(self, mg: pp.MortarGrid) -> int:
        pass

    @abc.abstractmethod
    def discretize(
        self,
        sd_primary: pp.Grid,
        sd_secondary: pp.Grid,
        intf: pp.MortarGrid,
        data_primary: Dict,
        data_secondary: Dict,
        data_intf: Dict,
    ) -> None:
        pass

    def update_discretization(
        self,
        sd_primary: pp.Grid,
        sd_secondary: pp.Grid,
        intf: pp.MortarGrid,
        data_primary: Dict,
        data_secondary: Dict,
        data_intf: Dict,
    ) -> None:
        self.discretize(
            sd_primary, sd_secondary, intf, data_primary, data_secondary, data_intf
        )

    @abc.abstractmethod
    def assemble_matrix_rhs(
        self,
        sd_primary: pp.Grid,
        sd_secondary: pp.Grid,
        intf: pp.MortarGrid,
        data_primary: Dict,
        data_secondary: Dict,
        data_intf: Dict,
        matrix: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        pass

    def assemble_matrix(
        self,
        sd_primary: pp.Grid,
        sd_secondary: pp.Grid,
        intf: pp.MortarGrid,
        data_primary: Dict,
        data_secondary: Dict,
        data_intf: Dict,
        matrix: np.ndarray,
    ) -> np.ndarray:
        A, _ = self.assemble_matrix_rhs(
            sd_primary,
            sd_secondary,
            intf,
            data_primary,
            data_secondary,
            data_intf,
            matrix,
        )
        return A

    def assemble_rhs(
        self,
        sd_primary: pp.Grid,
        sd_secondary: pp.Grid,
        intf: pp.MortarGrid,
        data_primary: Dict,
        data_secondary: Dict,
        data_intf: Dict,
        matrix: np.ndarray,
    ) -> np.ndarray:
        _, b = self.assemble_matrix_rhs(
            sd_primary,
            sd_secondary,
            intf,
            data_primary,
            data_secondary,
            data_intf,
            matrix,
        )
        return b




