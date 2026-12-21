from __future__ import annotations

import copy
import itertools
import warnings
from itertools import count
from typing import Any, Optional, Union

import numpy as np
from scipy import sparse as sps

import porepy as pp
from porepy.utils import mcolon, tags



class Grid:
    _counter = count(0)
    __id: int


    def change_id(self, new_id):
        self.__id = new_id

    def __init__(
        self,
        dim: int,
        nodes: np.ndarray[Any, np.dtype[np.float64]],
        face_nodes: sps.csc_matrix,
        cell_faces: sps.csc_matrix,
        name: str,
        history: Optional[Union[str, list[str]]] = None,
        external_tags: Optional[dict[str, np.ndarray]] = None,
    ) -> None:
        if not (dim >= 0 and dim <= 3):
            raise ValueError("A grid has to be of dimension 0, 1, 2, or 3.")

        self.dim: int = dim

        self.nodes: np.ndarray = nodes

        self.cell_faces: sps.csc_matrix = cell_faces
        self.face_nodes: sps.csc_matrix = face_nodes

        self.name: str = name

        self.history: list[str]

        self.__id = next(self._counter)

        if history is None:
            self.history = []
        elif isinstance(history, list):
            self.history = history
        else:
            self.history = [history]

        self.num_nodes: int = nodes.shape[1]
        self.num_faces: int = face_nodes.shape[1]
        self.num_cells: int = cell_faces.shape[1]

        self.frac_num: int = -1

        self.parent_cell_ind: np.ndarray = np.arange(self.num_cells)

        self.global_point_ind: np.ndarray = np.arange(self.num_nodes)

        self._physical_name_index: int = -1

        self.well_num: int = -1

        self.periodic_face_map: np.ndarray

        self.frac_pairs: np.ndarray = np.array([[]], dtype=int)

        self.tags: dict[str, Any]
        if external_tags is None:
            self.tags = {}
            self.initiate_face_tags()
            self.update_boundary_face_tag()

            self.initiate_node_tags()
            self.update_boundary_node_tag()
        else:
            self.tags = external_tags
            self._check_tags()

        self.face_areas: np.ndarray
        self.face_centers: np.ndarray
        self.face_normals: np.ndarray
        self.cell_centers: np.ndarray
        self.cell_volumes: np.ndarray

    @property
    def id(self) -> int:
        return self.__id

    def copy(self) -> pp.Grid:
        h = Grid(
            self.dim,
            self.nodes.copy(),
            self.face_nodes.copy(),
            self.cell_faces.copy(),
            name=self.name,
            history=self.history,
        )
        copy_attributes = [
            "cell_volumes",
            "cell_centers",
            "face_centers",
            "face_normals",
            "face_areas",
            "tags",
            "periodic_face_map",
        ]
        for attr in copy_attributes:
            if hasattr(self, attr):
                setattr(h, attr, copy.deepcopy(getattr(self, attr)))

        return h

    def __repr__(self) -> str:
        s = f"Grid with name {self.name} and id {self.id}" + "\n"
        s = "Grid history: " + ", ".join(self.history) + "\n"
        s += "Number of cells " + str(self.num_cells) + "\n"
        s += "Number of faces " + str(self.num_faces) + "\n"
        s += "Number of nodes " + str(self.num_nodes) + "\n"
        s += "Dimension " + str(self.dim)
        return s

    def __str__(self) -> str:
        s = str()

        if "PointGrid" in self.name:
            s = "Point grid.\n"
            n = self.nodes
            s += "Coordinate: (" + str(n[0]) + ", " + str(n[1])
            s += ", " + str(n[2]) + ")\n"
            return s

        if "CartGrid" in self.name:
            s = "Cartesian grid in " + str(self.dim) + " dimensions.\n"
        elif "TensorGrid" in self.name:
            s = "Tensor grid in " + str(self.dim) + " dimensions.\n"
        elif "StructuredTriangleGrid" in self.name:
            s = "Structured triangular grid.\n"
        elif "TriangleGrid" in self.name:
            s = "Triangular grid. \n"
        elif "StructuredTetrahedralGrid" in self.name:
            s = "Structured tetrahedral grid.\n"
        elif "TetrahedralGrid" in self.name:
            s = "Tetrahedral grid.\n"
        else:
            s = " ".join(self.name) + "\n"
        s = s + "Number of cells " + str(self.num_cells) + "\n"
        s = s + "Number of faces " + str(self.num_faces) + "\n"
        s = s + "Number of nodes " + str(self.num_nodes) + "\n"

        return s

    def compute_geometry(self) -> None:
        self.history.append("Compute geometry")

        if self.dim == 0:
            self._compute_geometry_0d()
        elif self.dim == 1:
            self._compute_geometry_1d()
        elif self.dim == 2:
            self._compute_geometry_2d()
        else:
            self._compute_geometry_3d()

    def _compute_geometry_0d(self) -> None:
        self.face_areas = np.zeros(0)
        self.face_centers = self.nodes
        self.face_normals = np.zeros((3, 0))

        self.cell_volumes = np.ones(self.num_cells, dtype=float)
        if not hasattr(self, "cell_centers"):
            raise ValueError("Can not compute geometry of 0d grid without cell centers")

    def _compute_geometry_1d(self) -> None:
        self.face_areas = np.ones(self.num_faces)

        fn = self.face_nodes.indices
        n = fn.size
        self.face_centers = self.nodes[:, fn]

        self.face_normals = np.tile(
            pp.map_geometry.compute_tangent(self.nodes), (n, 1)
        ).T

        cf = self.cell_faces.indices
        xf1 = self.face_centers[:, cf[::2]]
        xf2 = self.face_centers[:, cf[1::2]]

        self.cell_volumes = np.linalg.norm(xf1 - xf2, axis=0)
        self.cell_centers = 0.5 * (xf1 + xf2)


        def nrm(u):
            return np.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])

        [fi, ci, val] = sps.find(self.cell_faces)
        _, idx = np.unique(fi, return_index=True)
        sgn = val[idx]
        fc = self.face_centers[:, fi[idx]]
        cc = self.cell_centers[:, ci[idx]]
        v = fc - cc
        vn = v + nrm(v) * self.face_normals[:, fi[idx]] * 0.001
        flip = np.logical_or(
            np.logical_and(nrm(v) > nrm(vn), sgn > 0),
            np.logical_and(nrm(v) < nrm(vn), sgn < 0),
        )
        self.face_normals[:, flip] *= -1

    def _compute_geometry_2d(self) -> None:
        fn_orient = sps.csc_matrix(self.face_nodes, dtype=int, copy=True)
        fn_orient.data = -np.power(-1, np.arange(fn_orient.data.size))

        is_oriented = (fn_orient * self.cell_faces).nnz == 0
        if not is_oriented:
            warnings.warn(
                "Orientations in face_nodes and cell_faces are inconsistent. "
                "Fall back on an implementation that assumes all cells are convex."
            )

        tangent = self.nodes * fn_orient
        self.face_areas = np.sqrt(np.square(tangent).sum(axis=0))
        self.face_centers = 0.5 * self.nodes * np.abs(fn_orient)

        faceno, cellno, cf_orient = sps.find(self.cell_faces)
        cx = np.bincount(cellno, weights=self.face_centers[0, faceno])
        cy = np.bincount(cellno, weights=self.face_centers[1, faceno])
        cz = np.bincount(cellno, weights=self.face_centers[2, faceno])
        temp_cell_centers = np.vstack((cx, cy, cz)) / np.bincount(cellno)

        subsimplex_heights = self.face_centers[:, faceno] - temp_cell_centers[:, cellno]
        subsimplex_normals = 0.5 * np.cross(
            subsimplex_heights, cf_orient * tangent[:, faceno], axis=0
        )

        if is_oriented:
            plane_normal = subsimplex_normals.sum(axis=1)
            plane_normal /= np.linalg.norm(plane_normal)
        else:
            plane_normal = pp.map_geometry.compute_normal(self.nodes)

        self.face_normals = np.cross(tangent, plane_normal, axis=0)

        subsimplex_volumes = np.dot(plane_normal, subsimplex_normals)

        if not is_oriented:
            subsimplex_volumes = np.abs(subsimplex_volumes)

            flip = (
                cf_orient
                * np.sum(subsimplex_heights * self.face_normals[:, faceno], axis=0)
            ) < 0
            flip = np.bincount(faceno, weights=flip).astype(bool)
            self.face_normals[:, flip] *= -1

        self.cell_volumes = np.bincount(cellno, weights=subsimplex_volumes)

        assert np.all(self.cell_volumes >= 0)

        sub_centroids = (
            temp_cell_centers[:, cellno] + 2 * self.face_centers[:, faceno]
        ) / 3
        ccx = np.bincount(cellno, weights=subsimplex_volumes * sub_centroids[0])
        ccy = np.bincount(cellno, weights=subsimplex_volumes * sub_centroids[1])
        ccz = np.bincount(cellno, weights=subsimplex_volumes * sub_centroids[2])

        self.cell_centers = np.vstack((ccx, ccy, ccz)) / self.cell_volumes

    def _compute_geometry_3d(self) -> None:
        num_face_nodes = self.face_nodes.nnz
        face_node_ptr = self.face_nodes.indptr

        num_nodes_per_face = face_node_ptr[1:] - face_node_ptr[:-1]

        face_nodes = self.face_nodes.indices
        face_node_ind = pp.matrix_operations.rldecode(
            np.arange(self.num_faces), num_nodes_per_face
        )

        next_node = np.arange(num_face_nodes) + 1
        next_node[face_node_ptr[1:] - 1] = face_node_ptr[:-1]

        edge_2_face = sps.coo_matrix(
            (np.ones(num_face_nodes), (np.arange(num_face_nodes), face_node_ind))
        ).tocsc()

        tmp_face_center = self.nodes[:, face_nodes] * edge_2_face / num_nodes_per_face
        tmp_face_center = edge_2_face * tmp_face_center.transpose()

        along_edge = self.nodes[:, face_nodes[next_node]] - self.nodes[:, face_nodes]
        face_2_node = tmp_face_center.transpose() - self.nodes[:, face_nodes]

        sub_normals = (
            np.vstack(
                (
                    along_edge[1] * face_2_node[2] - along_edge[2] * face_2_node[1],
                    along_edge[2] * face_2_node[0] - along_edge[0] * face_2_node[2],
                    along_edge[0] * face_2_node[1] - along_edge[1] * face_2_node[0],
                )
            )
            / 2
        )

        def nrm(v):
            return np.sqrt(np.sum(v * v, axis=0))

        sub_areas = nrm(sub_normals)

        sub_centroids = (
            self.nodes[:, face_nodes]
            + self.nodes[:, face_nodes[next_node]]
            + tmp_face_center.transpose()
        ) / 3

        face_normals = sub_normals * edge_2_face
        face_areas = edge_2_face.transpose() * sub_areas

        sub_normals_sign = np.sign(
            np.sum(
                sub_normals * (edge_2_face * face_normals.transpose()).transpose(),
                axis=0,
            )
        )

        face_centers = sub_areas * sub_centroids * edge_2_face / face_areas

        self.face_centers = face_centers
        self.face_normals = face_normals
        self.face_areas = face_areas


        edge_2_cell = edge_2_face * np.abs(self.cell_faces)
        edge_2_cell.sort_indices()


        cell_numbers = pp.matrix_operations.rldecode(
            np.arange(self.num_cells), np.diff(edge_2_cell.indptr)
        )
        edge_numbers = edge_2_cell.indices
        face_numbers = face_node_ind[edge_numbers]

        num_cell_edges = edge_2_cell.indptr[1:] - edge_2_cell.indptr[:-1]

        def bincount_nd(arr, weights):
            dim = weights.shape[0]
            sz = arr.max() + 1

            count = np.zeros((dim, sz))
            for iter1 in range(dim):
                count[iter1] = np.bincount(arr, weights=weights[iter1], minlength=sz)
            return count

        tmp_cell_centers = bincount_nd(
            cell_numbers, face_centers[:, face_numbers] / num_cell_edges[cell_numbers]
        )

        dist_cellcenter_subface = (
            sub_centroids[:, edge_numbers] - tmp_cell_centers[:, cell_numbers]
        )

        orientation = np.squeeze(self.cell_faces[face_numbers, cell_numbers].A)

        outer_normals = (
            sub_normals[:, edge_numbers] * orientation * sub_normals_sign[edge_numbers]
        )

        tet_volumes = np.sum(dist_cellcenter_subface * outer_normals, axis=0) / 3

        if not np.all(tet_volumes > -1e-12):
            raise ValueError("Some tetrahedra have negative volume")

        cell_volumes = np.bincount(cell_numbers, weights=tet_volumes)
        tri_centroids = 3 / 4 * dist_cellcenter_subface

        rel_centroid = (
            bincount_nd(cell_numbers, tet_volumes * tri_centroids) / cell_volumes
        )
        cell_centers = tmp_cell_centers + rel_centroid

        self.cell_centers = cell_centers
        self.cell_volumes = cell_volumes

    def cell_nodes(self) -> sps.csc_matrix:
        mat = (self.face_nodes * np.abs(self.cell_faces)) > 0
        return mat

    def num_cell_nodes(self) -> np.ndarray:
        return self.cell_nodes().sum(axis=0).A.ravel("F")


    def get_all_boundary_faces(self) -> np.ndarray:
        return self._indices(tags.all_face_tags(self.tags))


    def get_boundary_faces(self) -> np.ndarray:
        return self._indices(self.tags["domain_boundary_faces"])

    def get_internal_faces(self) -> np.ndarray:
        return np.setdiff1d(
            np.arange(self.num_faces), self.get_all_boundary_faces(), assume_unique=True
        )

    def get_boundary_nodes(self) -> np.ndarray:
        return self._indices(self.tags["domain_boundary_nodes"])

    def update_boundary_face_tag(self) -> None:
        zeros = np.zeros(self.num_faces, dtype=bool)
        self.tags["domain_boundary_faces"] = zeros
        if self.dim > 0:
            bd_faces = np.argwhere(np.diff(self.cell_faces.tocsr().indptr) == 1).ravel()
            self.tags["domain_boundary_faces"][bd_faces] = True


    def update_boundary_node_tag(self) -> None:
        mask = {
            "domain_boundary_faces": "domain_boundary_nodes",
            "fracture_faces": "fracture_nodes",
            "tip_faces": "tip_nodes",
        }
        zeros = np.zeros(self.num_nodes, dtype=bool)

        for face_tag, node_tag in mask.items():
            self.tags[node_tag] = zeros.copy()
            faces = np.where(self.tags[face_tag])[0]
            if faces.size > 0:
                first = self.face_nodes.indptr[faces]
                second = self.face_nodes.indptr[faces + 1]
                nodes = self.face_nodes.indices[mcolon.mcolon(first, second)]
                self.tags[node_tag][nodes] = True

    def cell_diameters(self, cn: Optional[sps.spmatrix] = None) -> np.ndarray:
        if self.dim == 0:
            return np.zeros(1)

        def comb(n):
            return np.fromiter(
                itertools.chain.from_iterable(itertools.combinations(n, 2)), n.dtype
            ).reshape((2, -1), order="F")

        def diam(n):
            return np.amax(
                np.linalg.norm(self.nodes[:, n[0, :]] - self.nodes[:, n[1, :]], axis=0)
            )

        if cn is None:
            cn = self.cell_nodes()
        return np.array(
            [
                diam(comb(cn.indices[cn.indptr[c] : cn.indptr[c + 1]]))
                for c in np.arange(self.num_cells)
            ]
        )

    def cell_face_as_dense(self) -> np.ndarray:
        if self.num_faces == 0:
            return np.zeros((0, 2))
        n = self.cell_faces.tocsr()
        d = np.diff(n.indptr)
        rows = pp.matrix_operations.rldecode(np.arange(d.size), d)
        data = n.indices + 1
        cols = ((n.data + 1) / 2).astype(int)
        neighs = sps.coo_matrix((data, (rows, cols))).todense()
        neighs -= 1
        neighs = neighs.transpose().A.astype(int)
        return neighs[::-1]


    def signs_and_cells_of_boundary_faces(
        self, faces: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:

        IA = np.argsort(faces)
        IC = np.argsort(IA)

        fi, ci, sgn = sps.find(self.cell_faces[faces[IA], :])
        if fi.size != faces.size:
            raise ValueError("sign of internal faces does not make sense")

        fi_sorted = np.argsort(fi)
        sgn, ci = sgn[fi_sorted], ci[fi_sorted]
        sgn, ci = sgn[IC], ci[IC]
        return sgn, ci


    def initiate_face_tags(self) -> None:
        keys = tags.standard_face_tags()
        values = [np.zeros(self.num_faces, dtype=bool) for _ in keys]
        tags.add_tags(self, dict(zip(keys, values)))

    def initiate_node_tags(self) -> None:
        keys = tags.standard_node_tags()
        values = [np.zeros(self.num_nodes, dtype=bool) for _ in keys]
        tags.add_tags(self, dict(zip(keys, values)))

    def _check_tags(self) -> None:
        for key in tags.standard_node_tags():
            if key not in self.tags:
                raise ValueError(f"The tag key {key} must be specified")
            value: np.ndarray = self.tags[key]
            if not value.size == self.num_nodes:
                raise ValueError(f"Wrong size of value for tag {key}")

        for key in tags.standard_face_tags():
            if key not in self.tags:
                raise ValueError(f"The tag key {key} must be specified")
            value = self.tags[key]
            if not value.size == self.num_faces:
                raise ValueError(f"Wrong size of value for tag {key}")

    @staticmethod
    def _indices(true_false: np.ndarray) -> np.ndarray:
        return np.argwhere(true_false).ravel("F")
