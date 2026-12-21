from abc import abstractmethod


import porepy as pp
from porepy.numerics.discretization import Discretization


class EllipticDiscretization(Discretization):
    def __init__(self, keyword: str) -> None:
        self.keyword = keyword


    @abstractmethod
    def ndof(self, sd: pp.Grid) -> int:
        pass









