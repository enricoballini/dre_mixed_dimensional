from __future__ import annotations

import numpy as np

import porepy as pp

number = pp.number


class Units:
    m: number
    s: number
    kg: number
    K: number
    mol: number
    rad: number

    def __init__(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if not isinstance(value, (float, int)):
                raise ValueError("Input values must be of type number.")
            if key not in ["m", "s", "kg", "K", "mol", "rad"]:
                raise ValueError("Input keys must be valid base units.")

        self.m: number = kwargs.get("m", 1)
        self.s: number = kwargs.get("s", 1)
        if not np.isclose(self.s, 1):
            raise NotImplementedError("Non-unitary time scaling is not implemented.")

        self.kg: number = kwargs.get("kg", 1)
        self.K: number = kwargs.get("K", 1)
        self.mol: number = kwargs.get("mol", 1)
        self.rad: number = kwargs.get("rad", 1)

    @property
    def Pa(self) -> number:
        return self.kg / (self.m * self.s**2)

    @property
    def J(self) -> number:
        return self.kg * self.m**2 / self.s**2

    @property
    def N(self) -> number:
        return self.kg * self.m / self.s**2

    @property
    def W(self) -> number:
        return self.kg * self.m**2 / self.s**3

    @property
    def degree(self) -> number:
        return self.rad * 180 / np.pi
