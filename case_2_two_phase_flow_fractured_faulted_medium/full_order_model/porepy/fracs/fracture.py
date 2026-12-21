from __future__ import annotations

import abc
from typing import Generator, Optional

import numpy as np
from numpy.typing import ArrayLike



class Fracture(abc.ABC):
    def __init__(
        self,
        points: ArrayLike,
        tags: Optional[ArrayLike] = None,
        index: Optional[int] = None,
        sort_points: bool = True,
    ):
        self.pts: np.ndarray = np.asarray(points, dtype=float)
        self._check_pts()

        if sort_points:
            self.sort_points()

        self.normal: np.ndarray = self.compute_normal()
        self.center: np.ndarray = self.compute_centroid()
        self.orig_pts: np.ndarray = self.pts.copy()
        if tags is None:
            self.tags: np.ndarray = np.full((0,), -1, dtype=np.int8)
        else:
            self.tags = np.asarray(tags, dtype=np.int8)

        self.index: Optional[int] = index

    def __repr__(self) -> str:
        return self.__str__()

    def __str__(self) -> str:
        s = "Points: \n"
        s += str(self.pts) + "\n"
        s += "Center: \n" + str(self.center) + "\n"
        s += "Normal: \n" + str(self.normal)
        return s

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Fracture):
            return NotImplemented
        return self.index == other.index

    def set_index(self, i: int):
        self.index = i

    def points(self) -> Generator[np.ndarray, None, None]:
        for i in range(self.pts.shape[1]):
            yield self.pts[:, i].reshape((-1, 1))

    def segments(self) -> Generator[np.ndarray, None, None]:
        sz = self.pts.shape[1]
        for i in range(sz):
            yield self.pts[:, np.array([i, i + 1]) % sz]


    def copy(self) -> Fracture:
        return type(self)(self.pts.copy(), index=self.index)

    @abc.abstractmethod
    def sort_points(self) -> np.ndarray:
        pass


    @abc.abstractmethod
    def compute_centroid(self) -> np.ndarray:
        pass

    @abc.abstractmethod
    def compute_normal(self) -> np.ndarray:
        pass

    @abc.abstractmethod
    def _check_pts(self) -> None:
        pass
