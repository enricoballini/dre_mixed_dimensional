from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np
import numpy.typing as npt

import porepy as pp


class Domain:
    def __init__(
        self,
        bounding_box: Optional[dict[str, pp.number]] = None,
        polytope: Optional[list[np.ndarray]] = None,
    ) -> None:

        if bounding_box is not None and polytope is not None:
            raise ValueError("Too many arguments. Expected box OR polytope.")

        self.bounding_box: dict[str, pp.number]

        self.polytope: list[np.ndarray]

        self.dim: int

        self.is_boxed: bool

        if bounding_box is not None:
            self.bounding_box = bounding_box
            self.polytope = self.polytope_from_bounding_box()
            self.dim = bounding_box_dimension(bounding_box)
            self.is_boxed = True
        elif polytope is not None:
            self.polytope = polytope
            self.dim = polytope[0].shape[0]
            self.bounding_box = self.bounding_box_from_polytope()
            self.is_boxed = False
        else:
            raise ValueError("Not enough arguments. Expected box OR polytope.")

    def __repr__(self) -> str:
        if self.is_boxed:
            s = f"pp.Domain(bounding_box={self.bounding_box})"
        else:
            s = f"pp.Domain(polytope=\n {self.polytope} \n )"
        return s

    def __str__(self) -> str:
        if self.is_boxed:
            if self.dim == 2:
                s = f"Rectangle with bounding box: {self.bounding_box}."
            else:
                s = f"Cuboid with bounding box: {self.bounding_box}."
        else:
            if self.dim == 2:
                s = (
                    f"Polygon with {len(self.polytope)} sides and bounding box: "
                    f"{self.bounding_box}."
                )
            else:
                s = (
                    f"Polyhedron with {len(self.polytope)} bounding planes and "
                    f"bounding box: {self.bounding_box}."
                )

        return s

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, pp.Domain):
            return NotImplemented
        else:
            check = []
            for item_self, item_other in zip(self.polytope, other.polytope):
                check.append(np.all(item_self == item_other))
            return all(check)

    def bounding_box_from_polytope(self) -> dict[str, pp.number]:
        if self.dim == 2:

            polygon = np.empty(shape=(len(self.polytope), 4))
            for idx, side in enumerate(self.polytope):
                polygon[idx, :] = np.concatenate(side)

            xmin = np.min(polygon[:, :1])
            xmax = np.max(polygon[:, :1])
            ymin = np.min(polygon[:, 2:])
            ymax = np.max(polygon[:, 2:])

            box = {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax}

        else:

            x_coo = []
            y_coo = []
            z_coo = []

            for polygon in self.polytope:
                x_coo.append(polygon[0])
                y_coo.append(polygon[1])
                z_coo.append(polygon[2])

            x = np.concatenate(x_coo, axis=0)
            y = np.concatenate(y_coo, axis=0)
            z = np.concatenate(z_coo, axis=0)

            box = {
                "xmin": np.min(x),
                "xmax": np.max(x),
                "ymin": np.min(y),
                "ymax": np.max(y),
                "zmin": np.min(z),
                "zmax": np.max(z),
            }

        return box

    def polytope_from_bounding_box(self) -> list[np.ndarray]:
        if "zmin" in self.bounding_box.keys() and "zmax" in self.bounding_box.keys():
            polytope = self._polyhedron_from_bounding_box()
        else:
            polytope = self._polygon_from_bounding_box()

        return polytope

    def _polygon_from_bounding_box(self) -> list[np.ndarray]:
        x0 = self.bounding_box["xmin"]
        x1 = self.bounding_box["xmax"]
        y0 = self.bounding_box["ymin"]
        y1 = self.bounding_box["ymax"]

        west = np.array([[x0, x0], [y0, y1]])
        east = np.array([[x1, x1], [y1, y0]])
        south = np.array([[x1, x0], [y0, y0]])
        north = np.array([[x0, x1], [y1, y1]])

        bound_lines = [west, east, south, north]

        return bound_lines

    def _polyhedron_from_bounding_box(self) -> list[np.ndarray]:
        x0 = self.bounding_box["xmin"]
        x1 = self.bounding_box["xmax"]
        y0 = self.bounding_box["ymin"]
        y1 = self.bounding_box["ymax"]
        z0 = self.bounding_box["zmin"]
        z1 = self.bounding_box["zmax"]

        west = np.array([[x0, x0, x0, x0], [y0, y1, y1, y0], [z0, z0, z1, z1]])
        east = np.array([[x1, x1, x1, x1], [y0, y1, y1, y0], [z0, z0, z1, z1]])
        south = np.array([[x0, x1, x1, x0], [y0, y0, y0, y0], [z0, z0, z1, z1]])
        north = np.array([[x0, x1, x1, x0], [y1, y1, y1, y1], [z0, z0, z1, z1]])
        bottom = np.array([[x0, x1, x1, x0], [y0, y0, y1, y1], [z0, z0, z0, z0]])
        top = np.array([[x0, x1, x1, x0], [y0, y0, y1, y1], [z1, z1, z1, z1]])

        bound_planes = [west, east, south, north, bottom, top]

        return bound_planes


class DomainSides(NamedTuple):
    all_bf: npt.NDArray[np.int_]

    east: npt.NDArray[np.bool_]

    west: npt.NDArray[np.bool_]

    north: npt.NDArray[np.bool_]

    south: npt.NDArray[np.bool_]

    top: npt.NDArray[np.bool_]

    bottom: npt.NDArray[np.bool_]


def bounding_box_dimension(bounding_box: dict[str, pp.number]) -> int:
    kw_1d = "xmin" and "xmax"
    kw_2d = kw_1d and "ymin" and "ymax"
    kw_3d = kw_2d and "zmin" and "zmax"

    if kw_3d in bounding_box.keys():
        return 3
    elif kw_2d in bounding_box.keys():
        return 2
    elif kw_1d in bounding_box.keys():
        return 1
    else:
        raise ValueError






