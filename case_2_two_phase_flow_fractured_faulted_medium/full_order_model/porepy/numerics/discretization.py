import abc
from typing import Dict, Union

import numpy as np
import scipy.sparse as sps

import porepy as pp


class Discretization(abc.ABC):
    def __init__(self, keyword: str) -> None:
        self.keyword = keyword

    def __repr__(self) -> str:
        s = f"Discretization of type {self.__class__.__name__}"
        if hasattr(self, "keyword"):
            s += f" with keyword {self.keyword}"
        return s

    @abc.abstractmethod
    def ndof(self, g: pp.Grid) -> int:
        pass

    @abc.abstractmethod
    def discretize(self, g: pp.Grid, data: Dict) -> None:
        pass

    def update_discretization(self, g: pp.Grid, data: Dict) -> None:
        self.discretize(g, data)

    @abc.abstractmethod
    def assemble_matrix_rhs(
        self, g: pp.Grid, data: Dict
    ) -> Union[sps.spmatrix, np.ndarray]:
        pass

    def assemble_matrix(self, g: pp.Grid, data: Dict) -> sps.spmatrix:
        A, _ = self.assemble_matrix_rhs(g, data)
        return A

    def assemble_rhs(self, g: pp.Grid, data: Dict) -> np.ndarray:
        _, b = self.assemble_matrix_rhs(g, data)
        return b


