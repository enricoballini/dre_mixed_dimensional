from __future__ import annotations

import warnings
from enum import Enum
from itertools import count
from typing import Optional, Union

import numpy as np
from scipy import sparse as sps

import porepy as pp


class MortarSides(Enum):
    NONE_SIDE = 0
    LEFT_SIDE = 1
    RIGHT_SIDE = 2


class MortarGrid:
    _counter = count(0)
    __id: int


    def change_id(self, new_id):
        self.__id = new_id

    def __init__(
        self,
        dim: int,
        side_grids: dict[MortarSides, pp.Grid],
        primary_secondary: Optional[sps.spmatrix] = None,
        codim: int = 1,
        name: Union[str, list[str]] = "",
        face_duplicate_ind: Optional[np.ndarray] = None,
        tol: float = 1e-6,
    ) -> None:
        if dim == 3:
            raise ValueError("A mortar grid cannot be 3d")
        if not np.all([g.dim == dim for g in side_grids.values()]):
            raise ValueError("All the mortar grids have to have the same dimension")

        self.dim = dim

        self.codim = codim

        self.side_grids: dict[MortarSides, pp.Grid] = side_grids.copy()

        self.sides: np.ndarray = np.array(list(self.side_grids.keys()))

        self.__id = next(self._counter)

        if not (self.num_sides() == 1 or self.num_sides() == 2):
            raise ValueError("The number of sides have to be 1 or 2")
        if face_duplicate_ind is not None and codim == 2:
            raise ValueError("Co-dimension 2 interfaces have no faces to duplicate")

        self.name: list[str]
        if isinstance(name, list):
            self.name = name
        else:
            self.name = [name]
        self.name.append("mortar_grid")

        self.tol = tol

        self.num_cells: int = np.sum(
            [g.num_cells for g in self.side_grids.values()], dtype=int
        )

        self.cell_volumes: np.ndarray = np.hstack(
            [g.cell_volumes for g in self.side_grids.values()]
        )

        self.cell_centers: np.ndarray = np.hstack(
            [g.cell_centers for g in self.side_grids.values()]
        )

        if not (primary_secondary is None):
            self._init_projections(primary_secondary, face_duplicate_ind)
            self._set_projections()

    @property
    def id(self):
        return self.__id

    def __repr__(self) -> str:
        s = (
            "Mortar grid with history "
            + ", ".join(self.name)
            + f" and id {self.id}.\n"
            + f"Dimension {self.dim} and codimension {self.codim}\n"
            + f"Number of cells {self.num_cells}\n"
            + f"Number of sides {len(self.side_grids)}\n"
            + "Number of cells in lower-dimensional neighbor "
            + f"{self.mortar_to_secondary_int().shape[0]}\n"
        )
        if self.codim < 2:
            s += (
                "Number of faces in higher-dimensional neighbor "
                + f"{self.mortar_to_primary_int().shape[0]}\n"
            )
        else:
            s += (
                "Number of cells in higher-dimensional neighbor "
                + f"{self.mortar_to_primary_int().shape[0]}\n"
            )

        return s

    def __str__(self) -> str:
        s = (
            "Mortar grid with history "
            + ", ".join(self.name)
            + f" and id {self.id}.\n"
            + f"Dimension {self.dim} and codimension {self.codim}\n"
            + f"Number of cells {self.num_cells}"
        )
        return s

    def compute_geometry(self) -> None:
        for g in self.side_grids.values():
            g.compute_geometry()

        self.num_cells = np.sum(
            [g.num_cells for g in self.side_grids.values()], dtype=int
        )
        self.cell_volumes = np.hstack(
            [g.cell_volumes for g in self.side_grids.values()]
        )
        self.cell_centers = np.hstack(
            [g.cell_centers for g in self.side_grids.values()]
        )


    def update_mortar(
        self, new_side_grids: dict[MortarSides, pp.Grid], tol: Optional[float] = None
    ) -> None:


        if tol is None:
            tol = self.tol

        split_matrix_int, split_matrix_avg = {}, {}

        for side, new_g in new_side_grids.items():
            g = self.side_grids[side]
            if g.dim != new_g.dim:
                raise ValueError("Grid dimension has to be the same")

            if g.dim == 0:
                return
            elif g.dim == 1:
                mat_avg = pp.match_grids.match_1d(new_g, g, tol, scaling="averaged")
                mat_int = pp.match_grids.match_1d(new_g, g, tol, scaling="integrated")
            elif g.dim == 2:
                mat_avg = pp.match_grids.match_2d(new_g, g, tol, scaling="averaged")
                mat_int = pp.match_grids.match_2d(new_g, g, tol, scaling="integrated")
            else:
                raise ValueError

            split_matrix_avg[side] = mat_avg
            split_matrix_int[side] = mat_int

        matrix_blocks_avg: np.ndarray = np.empty(
            (self.num_sides(), self.num_sides()), dtype=object
        )
        matrix_blocks_int: np.ndarray = np.empty(
            (self.num_sides(), self.num_sides()), dtype=object
        )

        for pos, (side, g) in enumerate(self.side_grids.items()):
            matrix_blocks_avg[pos, pos] = split_matrix_avg.get(
                side, sps.identity(g.num_cells)
            )
            matrix_blocks_int[pos, pos] = split_matrix_int.get(
                side, sps.identity(g.num_cells)
            )

        matrix_avg: sps.spmatrix = sps.bmat(matrix_blocks_avg)
        matrix_int: sps.spmatrix = sps.bmat(matrix_blocks_int)

        self._primary_to_mortar_avg: sps.spmatrix = (
            pp.matrix_operations.optimized_compressed_storage(
                matrix_avg * self._primary_to_mortar_avg
            )
        )
        self._primary_to_mortar_int: sps.spmatrix = (
            pp.matrix_operations.optimized_compressed_storage(
                matrix_int * self._primary_to_mortar_int
            )
        )
        self._secondary_to_mortar_avg: sps.spmatrix = (
            pp.matrix_operations.optimized_compressed_storage(
                matrix_avg * self._secondary_to_mortar_avg
            )
        )
        self._secondary_to_mortar_int: sps.spmatrix = (
            pp.matrix_operations.optimized_compressed_storage(
                matrix_int * self._secondary_to_mortar_int
            )
        )

        self._set_projections()

        for side, g in new_side_grids.items():
            self.side_grids[side] = g.copy()

        self.compute_geometry()

        self._check_mappings()

    def update_secondary(self, new_g: pp.Grid, tol: Optional[float] = None) -> None:
        if tol is None:
            tol = self.tol

        if self.dim != new_g.dim:
            raise NotImplementedError(
                """update_secondary() is only implemented when the secondary
                grid has the same dimension as the mortar grid"""
            )

        split_matrix_avg, split_matrix_int = {}, {}

        for side, g in self.side_grids.items():
            if g.dim != new_g.dim:
                raise ValueError("Grid dimension has to be the same")

            if self.dim == 0:
                return
            elif self.dim == 1:
                mat_avg = pp.match_grids.match_1d(g, new_g, tol, scaling="averaged")
                mat_int = pp.match_grids.match_1d(g, new_g, tol, scaling="integrated")

            elif self.dim == 2:
                mat_avg = pp.match_grids.match_2d(g, new_g, tol, scaling="averaged")
                mat_int = pp.match_grids.match_2d(g, new_g, tol, scaling="integrated")
            else:
                raise ValueError

            split_matrix_avg[side] = mat_avg
            split_matrix_int[side] = mat_int
        matrix_avg = np.empty((self.num_sides(), 1), dtype=object)
        matrix_int = np.empty((self.num_sides(), 1), dtype=object)

        for pos, (side, _) in enumerate(self.side_grids.items()):
            matrix_avg[pos] = split_matrix_avg[side]
            matrix_int[pos] = split_matrix_int[side]

        self._secondary_to_mortar_avg = sps.bmat(matrix_avg, format="csc")
        self._secondary_to_mortar_int = sps.bmat(matrix_int, format="csc")

        self._set_projections(primary=False)

        self._check_mappings()

    def update_primary(
        self,
        g_new: pp.Grid,
        g_old: pp.Grid,
        tol: Optional[float] = None,
    ) -> None:


        if tol is None:
            tol = self.tol

        if self.dim == 0:
            _, old_faces, _ = sps.find(self._primary_to_mortar_int)
            old_nodes = g_old.face_centers[:, old_faces]

            new_faces = g_new.get_all_boundary_faces()
            new_nodes = g_new.face_centers[:, new_faces]

            for i in range(1, old_nodes.shape[1]):
                is_same = (
                    pp.distances.point_pointset(old_nodes[:, 0], old_nodes[:, i]) < tol
                )
                if not is_same:
                    raise ValueError(
                        "0d->1d mappings must map to the same physical point"
                    )
            old_nodes = old_nodes[:, 0]
            mask = pp.distances.point_pointset(old_nodes, new_nodes) < tol
            new_faces = new_faces[mask]

            shape = (g_old.num_faces, g_new.num_faces)
            matrix_DIJ = (np.ones(old_faces.shape), (old_faces, new_faces))
            split_matrix_int = sps.csc_matrix(matrix_DIJ, shape=shape)
            split_matrix_avg = split_matrix_int.copy()

        elif self.dim == 1:
            split_matrix_avg = pp.match_grids.match_grids_along_1d_mortar(
                self, g_new, g_old, tol, scaling="averaged"
            )
            split_matrix_int = pp.match_grids.match_grids_along_1d_mortar(
                self, g_new, g_old, tol, scaling="integrated"
            )
        else:
            raise NotImplementedError("Have not yet implemented this.")


        self._primary_to_mortar_int = self._primary_to_mortar_int * split_matrix_int
        self._primary_to_mortar_avg = self._primary_to_mortar_avg * split_matrix_avg

        self._set_projections(secondary=False)
        self._check_mappings()

    def num_sides(self) -> int:
        return len(self.side_grids)



    def primary_to_mortar_int(self, nd: int = 1) -> sps.spmatrix:
        return self._convert_to_vector_variable(self._primary_to_mortar_int, nd)

    def secondary_to_mortar_int(self, nd: int = 1) -> sps.spmatrix:
        return self._convert_to_vector_variable(self._secondary_to_mortar_int, nd)

    def primary_to_mortar_avg(self, nd: int = 1) -> sps.spmatrix:
        return self._convert_to_vector_variable(self._primary_to_mortar_avg, nd)

    def secondary_to_mortar_avg(self, nd: int = 1) -> sps.spmatrix:
        return self._convert_to_vector_variable(self._secondary_to_mortar_avg, nd)

    def mortar_to_primary_int(self, nd: int = 1) -> sps.spmatrix:
        return self._convert_to_vector_variable(self._mortar_to_primary_int, nd)

    def mortar_to_secondary_int(self, nd: int = 1) -> sps.spmatrix:
        return self._convert_to_vector_variable(self._mortar_to_secondary_int, nd)

    def mortar_to_primary_avg(self, nd: int = 1) -> sps.spmatrix:
        return self._convert_to_vector_variable(self._mortar_to_primary_avg, nd)

    def mortar_to_secondary_avg(self, nd: int = 1) -> sps.spmatrix:
        return self._convert_to_vector_variable(self._mortar_to_secondary_avg, nd)

    def _convert_to_vector_variable(
        self, matrix: sps.spmatrix, nd: int
    ) -> sps.spmatrix:
        if nd == 1:
            return matrix
        else:
            return sps.kron(matrix, sps.eye(nd)).tocsc()

    def sign_of_mortar_sides(self, nd: int = 1) -> sps.spmatrix:
        nc = self.num_cells
        if self.num_sides() == 1:
            warnings.warn(
                "Is it really meaningful to ask for signs of a one sided mortar grid?"
            )
            return sps.dia_matrix((np.ones(nc * nd), 0), shape=(nd * nc, nd * nc))
        elif self.num_sides() == 2:
            data = np.hstack(
                (
                    -np.ones(self.side_grids[MortarSides.LEFT_SIDE].num_cells * nd),
                    np.ones(self.side_grids[MortarSides.RIGHT_SIDE].num_cells * nd),
                )
            )
            return sps.dia_matrix((data, 0), shape=(nd * nc, nd * nc))

    def cell_diameters(self) -> np.ndarray:
        diams = np.empty(self.num_sides(), dtype=object)
        for pos, (_, g) in enumerate(self.side_grids.items()):
            diams[pos] = g.cell_diameters()
        return np.concatenate(diams).ravel()

    def _check_mappings(self, tol: float = 1e-4) -> None:
        row_sum = self._primary_to_mortar_int.sum(axis=1)

        if not (row_sum.min() > tol):
            raise ValueError("Check not satisfied for the primary grid")

        row_sum = self._secondary_to_mortar_int.sum(axis=1)
        if not (row_sum.min() > tol):
            raise ValueError("Check not satisfied for the secondary grid")

    def _init_projections(
        self,
        primary_secondary: sps.spmatrix,
        face_duplicate_ind: Optional[np.ndarray] = None,
    ) -> None:
        secondary_f, primary_f, data = sps.find(primary_secondary)

        if (
            self.num_sides() == 2
            and (face_duplicate_ind is not None)
            and self.codim < 2
        ):
            is_second_side = np.in1d(primary_f, face_duplicate_ind)
            secondary_f = np.r_[
                secondary_f[~is_second_side], secondary_f[is_second_side]
            ]
            primary_f = np.r_[primary_f[~is_second_side], primary_f[is_second_side]]
            data = np.r_[data[~is_second_side], data[is_second_side]]

        if self.num_sides() == 2:
            sz = int(primary_f.size / 2)
            self._ind_face_on_other_side = primary_f[sz:]

        ix = np.argsort(secondary_f, kind="stable")
        if self.num_sides() == 2 and self.codim < 2:
            if not np.allclose(np.bincount(secondary_f), 2):
                raise ValueError(
                    """Each face in the higher dimensional grid must map to
                exactly two lower dimensional cells"""
                )
            ix = np.reshape(ix, (2, -1), order="F").ravel("C")

        secondary_f = secondary_f[ix]
        primary_f = primary_f[ix]
        data = data[ix]

        cells = np.arange(secondary_f.size)
        if not self.num_cells == cells.size:
            raise ValueError(
                """In the construction of MortarGrid it is assumed
            to be a one to one mapping between the mortar grid and the
            secondary mapping"""
            )

        shape_primary = (self.num_cells, primary_secondary.shape[1])
        shape_secondary = (self.num_cells, primary_secondary.shape[0])

        self._primary_to_mortar_int = pp.matrix_operations.optimized_compressed_storage(
            sps.csc_matrix(
                (data.astype(float), (cells, primary_f)), shape=shape_primary
            )
        )
        self._primary_to_mortar_avg = self._primary_to_mortar_int.copy()

        self._secondary_to_mortar_int = (
            pp.matrix_operations.optimized_compressed_storage(
                sps.csc_matrix(
                    (data.astype(float), (cells, secondary_f)), shape=shape_secondary
                )
            )
        )
        self._secondary_to_mortar_avg = self._secondary_to_mortar_int.copy()

    def _set_projections(self, primary: bool = True, secondary: bool = True) -> None:
        if primary:
            self._mortar_to_primary_int = (
                pp.matrix_operations.optimized_compressed_storage(
                    self._primary_to_mortar_avg.T
                )
            )
            self._mortar_to_primary_avg = (
                pp.matrix_operations.optimized_compressed_storage(
                    self._primary_to_mortar_int.T
                )
            )

        if secondary:
            self._mortar_to_secondary_int = (
                pp.matrix_operations.optimized_compressed_storage(
                    self._secondary_to_mortar_avg.T
                )
            )
            self._mortar_to_secondary_avg = (
                pp.matrix_operations.optimized_compressed_storage(
                    self._secondary_to_mortar_int.T
                )
            )
