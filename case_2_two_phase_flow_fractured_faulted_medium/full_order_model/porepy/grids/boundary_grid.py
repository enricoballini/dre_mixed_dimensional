from typing import Optional

import numpy as np
import scipy.sparse as sps

import porepy as pp


class BoundaryGrid(pp.Grid):
    def __init__(self, g: pp.Grid, name: Optional[str] = None) -> None:
        parent_boundary = g.tags["domain_boundary_faces"]

        self.num_cells: int = np.sum(parent_boundary)

        if name is None:
            name = "boundary_grid"
        self.name: str = name

        self._parent = g

        self.cell_centers = g.face_centers[:, parent_boundary]

        if g.dim == 0:
            raise ValueError("Boundary grids are not supported for 0d grids.")
        self.dim = g.dim - 1

        sz = self.num_cells

        self._proj = sps.coo_matrix(
            (np.ones(sz), (np.arange(sz), np.where(parent_boundary)[0])),
            shape=(self.num_cells, g.num_faces),
        ).tocsr()

    @property
    def projection(self) -> sps.spmatrix:
        return self._proj

    def __repr__(self) -> str:
        s = f"Boundary grid of dimension {self.dim} containing {self.num_cells}"
        s += "cells.\n"
        s += f"ID of parent grid: {self._parent.id}.\n"
        s += f"Dimension of the projection from the parent grid: {self._proj.shape}"
        return s

    def __str__(self) -> str:
        s = f"Boundary grid of dimension {self.dim} containing {self.num_cells} "
        s += f"cells.\n"
        s += f"ID of parent grid: {self._parent.id}\n"
        return s
