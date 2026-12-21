from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import scipy.sparse as sps

import porepy as pp


class Mpfa(pp.FVElliptic):
    def __init__(self, keyword: str) -> None:
        super(pp.Mpfa, self).__init__(keyword)

    def ndof(self, sd: pp.Grid) -> int:
        return sd.num_cells

    def discretize(self, sd: pp.Grid, data: dict) -> None:
        parameter_dictionary: dict = data[pp.PARAMETERS][self.keyword]
        matrix_dictionary: dict[str, sps.spmatrix] = data[pp.DISCRETIZATION_MATRICES][
            self.keyword
        ]
        vector_source_dim: int = parameter_dictionary.get("ambient_dimension", sd.dim)

        if sd.dim == 0:
            matrix_dictionary[self.flux_matrix_key] = sps.csc_matrix(
                (sd.num_faces, sd.num_cells)
            )
            matrix_dictionary[self.bound_flux_matrix_key] = sps.csc_matrix(
                (sd.num_faces, sd.num_faces)
            )
            matrix_dictionary[self.bound_pressure_cell_matrix_key] = sps.csc_matrix(
                (sd.num_faces, sd.num_cells)
            )
            matrix_dictionary[self.bound_pressure_face_matrix_key] = sps.csc_matrix(
                (sd.num_faces, sd.num_faces)
            )
            matrix_dictionary[self.vector_source_matrix_key] = sps.csc_matrix(
                (sd.num_faces, sd.num_cells * vector_source_dim)
            )
            matrix_dictionary[
                self.bound_pressure_vector_source_matrix_key
            ] = sps.csc_matrix((sd.num_faces, sd.num_faces * vector_source_dim))
            return

        k: pp.SecondOrderTensor = parameter_dictionary["second_order_tensor"]
        bnd: pp.BoundaryCondition = parameter_dictionary["bc"]

        eta: Optional[float] = parameter_dictionary.get("mpfa_eta", None)
        inverter: Literal["numba", "python"] = parameter_dictionary.get(
            "mpfa_inverter", "numba"
        )

        max_memory: int = parameter_dictionary.get("max_memory", 1e9)

        update: bool = parameter_dictionary.get("update_discretization", False)

        active_cells, active_faces = pp.fvutils.find_active_indices(
            parameter_dictionary, sd
        )

        if active_cells.size < sd.num_cells:
            active_grid, extracted_faces, _ = pp.partition.extract_subgrid(
                sd, active_cells
            )
            active_constit: pp.SecondOrderTensor = self._constit_for_subgrid(
                k, active_cells
            )

            active_bound: pp.BoundaryCondition = self._bc_for_subgrid(
                bnd, active_grid, extracted_faces, sd
            )
        else:
            active_grid = sd
            extracted_faces = active_faces
            active_constit = k
            active_bound = bnd

        nf = active_grid.num_faces
        nc = active_grid.num_cells

        active_flux = sps.csr_matrix((nf, nc))
        active_bound_flux = sps.csr_matrix((nf, nf))
        active_bound_pressure_cell = sps.csr_matrix((nf, nc))
        active_bound_pressure_face = sps.csr_matrix((nf, nf))

        if sd.dim == 2:
            cell_vector_dim: int = 2
        else:
            cell_vector_dim = max(1, vector_source_dim)

        active_vector_source = sps.csr_matrix((nf, nc * cell_vector_dim))
        active_bound_pressure_vector_source = sps.csr_matrix((nf, nc * cell_vector_dim))

        peak_memory_estimate = self._estimate_peak_memory(active_grid)

        for reg_i, (sub_sd, faces_in_subgrid, _, l2g_cells, l2g_faces) in enumerate(
            pp.fvutils.subproblems(active_grid, max_memory, peak_memory_estimate)
        ):

            loc_c: pp.SecondOrderTensor = self._constit_for_subgrid(
                active_constit, l2g_cells
            )

            loc_bnd: pp.BoundaryCondition = self._bc_for_subgrid(
                active_bound, sub_sd, l2g_faces, active_grid
            )
            discr_fields = self._flux_discretization(
                sub_sd,
                loc_c,
                loc_bnd,
                eta=eta,
                inverter=inverter,
                ambient_dimension=vector_source_dim,
            )

            eliminate_face = np.where(
                np.logical_not(np.in1d(l2g_faces, faces_in_subgrid))
            )[0]
            pp.fvutils.remove_nonlocal_contribution(eliminate_face, 1, *discr_fields)

            (
                loc_flux,
                loc_bound_flux,
                loc_bound_pressure_cell,
                loc_bound_pressure_face,
                loc_vector_source,
                loc_bound_pressure_vector_source,
            ) = discr_fields

            if (
                sub_sd.num_cells == active_grid.num_cells
                and sub_sd.num_faces == active_grid.num_faces
            ):
                active_flux = loc_flux
                active_bound_flux = loc_bound_flux
                active_bound_pressure_cell = loc_bound_pressure_cell
                active_bound_pressure_face = loc_bound_pressure_face
                active_vector_source = loc_vector_source
                active_bound_pressure_vector_source = loc_bound_pressure_vector_source
            else:
                face_map, cell_map = pp.fvutils.map_subgrid_to_grid(
                    active_grid, l2g_faces, l2g_cells, is_vector=False
                )
                active_flux += face_map * loc_flux * cell_map
                active_bound_flux += face_map * loc_bound_flux * face_map.transpose()

                active_bound_pressure_cell += (
                    face_map * loc_bound_pressure_cell * cell_map
                )
                active_bound_pressure_face += (
                    face_map * loc_bound_pressure_face * face_map.transpose()
                )
                _, cell_map_vec = pp.fvutils.map_subgrid_to_grid(
                    active_grid,
                    l2g_faces,
                    l2g_cells,
                    is_vector=True,
                    nd=cell_vector_dim,
                )
                active_vector_source += face_map * loc_vector_source * cell_map_vec
                active_bound_pressure_vector_source += (
                    face_map * loc_bound_pressure_vector_source * cell_map_vec
                )

        if (
            active_grid.num_cells == sd.num_cells
            and active_grid.num_faces == sd.num_faces
        ):
            flux_glob = active_flux
            bound_flux_glob = active_bound_flux
            bound_pressure_cell_glob = active_bound_pressure_cell
            bound_pressure_face_glob = active_bound_pressure_face

            vector_source_glob = active_vector_source
            bound_pressure_vector_source_glob = active_bound_pressure_vector_source
        else:
            face_map, cell_map = pp.fvutils.map_subgrid_to_grid(
                sd, extracted_faces, active_cells, is_vector=False
            )

            flux_glob = face_map * active_flux * cell_map
            bound_flux_glob = face_map * active_bound_flux * face_map.transpose()
            bound_pressure_cell_glob = face_map * active_bound_pressure_cell * cell_map
            bound_pressure_face_glob = (
                face_map * active_bound_pressure_face * face_map.transpose()
            )
            _, cell_map_vec = pp.fvutils.map_subgrid_to_grid(
                sd, extracted_faces, active_cells, is_vector=True, nd=cell_vector_dim
            )
            vector_source_glob = face_map * active_vector_source * cell_map_vec
            bound_pressure_vector_source_glob = (
                face_map * active_bound_pressure_vector_source * cell_map_vec
            )


        if sd.dim == 2:
            *_, R, dim, _ = pp.map_geometry.map_grid(sd)

            full_rot_mat = pp.matrix_operations.csr_matrix_from_blocks(
                np.tile(R.ravel(), (1, sd.num_cells)).ravel(),
                3,
                sd.num_cells,
            )
            dim_expanded = np.where(dim)[0].reshape(
                (-1, 1)
            ) + vector_source_dim * np.array(np.arange(sd.num_cells))
            glob_R = full_rot_mat[dim_expanded.ravel("F")]

            if sd.dim == vector_source_dim:
                glob_R = glob_R[:, dim_expanded.ravel("F")]

            vector_source_glob *= glob_R
            bound_pressure_vector_source_glob *= glob_R

        eliminate_faces = np.setdiff1d(np.arange(sd.num_faces), active_faces)
        pp.fvutils.remove_nonlocal_contribution(
            eliminate_faces,
            1,
            flux_glob,
            bound_flux_glob,
            bound_pressure_cell_glob,
            bound_pressure_face_glob,
            vector_source_glob,
            bound_pressure_vector_source_glob,
        )

        if update:
            matrix_dictionary[self.flux_matrix_key][active_faces] = flux_glob[
                active_faces
            ]
            matrix_dictionary[self.bound_flux_matrix_key][
                active_faces
            ] = bound_flux_glob[active_faces]
            matrix_dictionary[self.bound_pressure_cell_matrix_key][
                active_faces
            ] = bound_pressure_cell_glob[active_faces]
            matrix_dictionary[self.bound_pressure_face_matrix_key][
                active_faces
            ] = bound_pressure_face_glob[active_faces]

            matrix_dictionary[self.vector_source_matrix_key][
                active_faces
            ] = vector_source_glob[active_faces]
            matrix_dictionary[self.bound_pressure_vector_source_matrix_key][
                active_faces
            ] = bound_pressure_vector_source_glob[active_faces]

        else:
            matrix_dictionary[self.flux_matrix_key] = flux_glob
            matrix_dictionary[self.bound_flux_matrix_key] = bound_flux_glob
            matrix_dictionary[
                self.bound_pressure_cell_matrix_key
            ] = bound_pressure_cell_glob
            matrix_dictionary[
                self.bound_pressure_face_matrix_key
            ] = bound_pressure_face_glob
            matrix_dictionary[self.vector_source_matrix_key] = vector_source_glob
            matrix_dictionary[
                self.bound_pressure_vector_source_matrix_key
            ] = bound_pressure_vector_source_glob

    def update_discretization(self, sd: pp.Grid, data: dict) -> None:
        scalar_cell_right = [
            self.flux_matrix_key,
            self.bound_pressure_cell_matrix_key,
        ]
        vector_cell_right = [
            self.vector_source_matrix_key,
            self.bound_pressure_vector_source_matrix_key,
        ]

        scalar_face_right = [
            self.bound_flux_matrix_key,
            self.bound_pressure_face_matrix_key,
        ]

        scalar_face_left = [
            self.flux_matrix_key,
            self.bound_flux_matrix_key,
            self.vector_source_matrix_key,
            self.bound_pressure_vector_source_matrix_key,
            self.bound_pressure_cell_matrix_key,
            self.bound_pressure_face_matrix_key,
        ]

        vector_source_dim: int = data[pp.PARAMETERS][self.keyword].get(
            "ambient_dimension", sd.dim
        )
        pp.fvutils.partial_update_discretization(
            sd,
            data,
            self.keyword,
            self.discretize,
            dim=vector_source_dim,
            scalar_cell_right=scalar_cell_right,
            scalar_face_right=scalar_face_right,
            scalar_face_left=scalar_face_left,
            vector_cell_right=vector_cell_right,
        )

    def _flux_discretization(
        self,
        sd: pp.Grid,
        k: pp.SecondOrderTensor,
        bnd: pp.BoundaryCondition,
        inverter: Literal["python", "numba"],
        ambient_dimension: Optional[int] = None,
        eta: Optional[float] = None,
    ) -> tuple[
        sps.spmatrix,
        sps.spmatrix,
        sps.spmatrix,
        sps.spmatrix,
        sps.spmatrix,
        sps.spmatrix,
    ]:

        if eta is None:
            eta = pp.fvutils.determine_eta(sd)
        if ambient_dimension is None:
            ambient_dimension = sd.dim

        if sd.dim == 1:
            discr = pp.Tpfa(self.keyword)
            params = pp.Parameters(sd)
            params["bc"] = bnd
            params["second_order_tensor"] = k
            params["ambient_dimension"] = ambient_dimension

            d: dict = {
                pp.PARAMETERS: {self.keyword: params},
                pp.DISCRETIZATION_MATRICES: {self.keyword: {}},
            }
            discr.discretize(sd, d)
            matrix_dictionary = d[pp.DISCRETIZATION_MATRICES][self.keyword]

            return (
                matrix_dictionary[self.flux_matrix_key],
                matrix_dictionary[self.bound_flux_matrix_key],
                matrix_dictionary[self.bound_pressure_cell_matrix_key],
                matrix_dictionary[self.bound_pressure_face_matrix_key],
                matrix_dictionary[self.vector_source_matrix_key],
                matrix_dictionary[self.bound_pressure_vector_source_matrix_key],
            )

        elif sd.dim == 0:
            return (
                sps.csr_matrix((0, sd.num_cells)),
                sps.csr_matrix((0, 0)),
                sps.csr_matrix((0, sd.num_cells)),
                sps.csr_matrix((0, 0)),
                sps.csr_matrix((0, sd.num_cells * max(ambient_dimension, 1))),
                sps.csr_matrix((0, sd.num_cells * max(ambient_dimension, 1))),
            )


        if sd.dim == 2:
            sd = sd.copy()
            (
                cell_centers,
                face_normals,
                face_centers,
                R,
                _,
                nodes,
            ) = pp.map_geometry.map_grid(sd)
            sd.cell_centers = cell_centers
            sd.face_normals = face_normals
            sd.face_centers = face_centers
            sd.nodes = nodes

            k = k.copy()
            k.values = np.tensordot(R.T, np.tensordot(R, k.values, (1, 0)), (0, 1))
            k.values = np.delete(k.values, (2), axis=0)
            k.values = np.delete(k.values, (2), axis=1)

        subcell_topology = pp.fvutils.SubcellTopology(sd)

        if bnd.num_faces == subcell_topology.num_subfno_unique:
            subcell_bnd = bnd
            subface_rhs = True
        else:
            subcell_bnd = pp.fvutils.boundary_to_sub_boundary(bnd, subcell_topology)
            subface_rhs = False

        (
            nk_grad_all,
            cell_node_blocks,
            sub_cell_index,
        ) = pp.fvutils.scalar_tensor_vector_prod(sd, k, subcell_topology)


        pr_cont_grad_paired = pp.fvutils.compute_dist_face_cell(
            sd, subcell_topology, eta
        )

        darcy = -nk_grad_all[subcell_topology.unique_subfno]

        nk_grad_paired = subcell_topology.pair_over_subfaces(nk_grad_all)


        nk_cell = sps.coo_matrix(
            (np.zeros(1), (np.zeros(1), np.zeros(1))),
            shape=(subcell_topology.num_subfno, subcell_topology.num_cno),
        ).tocsr()


        sgn = sd.cell_faces[subcell_topology.fno, subcell_topology.cno].A
        pr_cont_cell_all = sps.coo_matrix(
            (sgn[0], (subcell_topology.subfno, subcell_topology.cno))
        ).tocsr()

        sgn_unique = sd.cell_faces[
            subcell_topology.fno_unique, subcell_topology.cno_unique
        ].A.ravel("F")


        num_nodes = np.diff(sd.face_nodes.indptr)
        sgn_scaled_by_subface_area = (
            subcell_bnd.robin_weight
            * sgn_unique
            * sd.face_areas[subcell_topology.fno_unique]
            / num_nodes[subcell_topology.fno_unique]
        )
        pr_trace_grad_all = sps.diags(sgn_scaled_by_subface_area) * pr_cont_grad_paired
        pr_trace_cell_all = sps.coo_matrix(
            (
                subcell_bnd.robin_weight[subcell_topology.subfno]
                * sd.face_areas[subcell_topology.fno]
                / num_nodes[subcell_topology.fno],
                (subcell_topology.subfno, subcell_topology.cno),
            )
        ).tocsr()

        del sgn, sgn_scaled_by_subface_area

        hf2f = sps.coo_matrix(
            (
                np.ones(subcell_topology.unique_subfno.size),
                (subcell_topology.fno_unique, subcell_topology.subfno_unique),
            ),
            shape=(sd.num_faces, subcell_topology.num_subfno_unique),
        )

        if hasattr(sd, "periodic_face_map"):
            indices = np.arange(sd.num_faces)
            indices[sd.periodic_face_map[1]] = sd.periodic_face_map[0]
            indptr = np.arange(sd.num_faces + 1)
            data = np.ones(sd.num_faces, dtype=int)
            periodic2face = sps.csr_matrix(
                (data, indices, indptr), (sd.num_faces, sd.num_faces)
            )
            hf2f = periodic2face * hf2f

        bound_exclusion = pp.fvutils.ExcludeBoundaries(
            subcell_topology, subcell_bnd, sd.dim
        )

        nk_grad_n = bound_exclusion.exclude_robin_dirichlet(nk_grad_paired)
        nk_cell = bound_exclusion.exclude_robin_dirichlet(nk_cell)

        if bound_exclusion.any_rob:
            nk_grad_r = bound_exclusion.keep_robin(nk_grad_paired)
            pr_trace_grad = bound_exclusion.keep_robin(pr_trace_grad_all)
            pr_trace_cell = bound_exclusion.keep_robin(pr_trace_cell_all)

        else:
            nk_grad_r = sps.csr_matrix((0, nk_grad_paired.shape[1]))
            pr_trace_grad = sps.csr_matrix((0, pr_trace_grad_all.shape[1]))
            pr_trace_cell = sps.csr_matrix((0, pr_trace_cell_all.shape[1]))

        pr_cont_grad = bound_exclusion.exclude_neumann_robin(pr_cont_grad_paired)
        pr_cont_cell = bound_exclusion.exclude_neumann_robin(pr_cont_cell_all)


        num_nk_cell = nk_cell.shape[0]
        num_nk_rob = nk_grad_r.shape[0]
        num_pr_cont_grad = pr_cont_grad.shape[0]

        grad_eqs = sps.vstack((nk_grad_n, nk_grad_r - pr_trace_grad, pr_cont_grad))

        full_scaling = pp.fvutils.diagonal_scaling_matrix(grad_eqs)

        grad_eqs = full_scaling * grad_eqs

        del nk_grad_n, nk_grad_r, pr_trace_grad

        rows2blk_diag, cols2blk_diag, size_of_blocks = self._block_diagonal_structure(
            sub_cell_index,
            cell_node_blocks,
            subcell_topology.nno_unique,
            bound_exclusion,
        )

        grad = rows2blk_diag * grad_eqs * cols2blk_diag

        del grad_eqs
        igrad = (
            cols2blk_diag
            * pp.matrix_operations.invert_diagonal_blocks(
                grad, size_of_blocks, method=inverter
            )
            * rows2blk_diag
        ) * full_scaling

        del grad, cols2blk_diag, rows2blk_diag


        rhs_cells = -sps.vstack(
            (
                nk_cell,
                -pr_trace_cell,
                pr_cont_cell,
            )
        )
        darcy_igrad = darcy * igrad

        flux = darcy_igrad * rhs_cells

        rhs_bound = self._create_bound_rhs(
            subcell_bnd,
            bound_exclusion,
            subcell_topology,
            sgn_unique,
            sd,
            num_nk_cell,
            num_nk_rob,
            num_pr_cont_grad,
            subface_rhs,
        )
        bound_flux = darcy_igrad * rhs_bound

        dist_cell, cell_centers = reconstruct_presssure(sd, subcell_topology, eta)
        dist_cell_igrad = dist_cell * igrad

        pressure_trace_cell = dist_cell_igrad * rhs_cells + cell_centers
        pressure_trace_bound = dist_cell_igrad * rhs_bound

        area_scaling = 1.0 / (hf2f * np.ones(hf2f.shape[1]))
        area_mat = hf2f * sps.diags(hf2f.T * area_scaling)
        if not subface_rhs:
            bound_flux = hf2f * bound_flux * hf2f.T
            flux = hf2f * flux
            pressure_trace_bound = area_mat * pressure_trace_bound * hf2f.T
            pressure_trace_cell = area_mat * pressure_trace_cell

        discr_vector_source, vector_source_bound = self._discretize_vector_source(
            sd,
            subcell_topology,
            bound_exclusion,
            darcy_igrad,
            dist_cell_igrad,
            nk_grad_all,
            nk_grad_paired,
        )

        sc2c = pp.fvutils.cell_vector_to_subcell(
            sd.dim, sub_cell_index, cell_node_blocks[0]
        )

        vector_source = hf2f * discr_vector_source * sc2c
        bound_pressure_vector_source = area_mat * vector_source_bound * sc2c

        return (
            flux,
            bound_flux,
            pressure_trace_cell,
            pressure_trace_bound,
            vector_source,
            bound_pressure_vector_source,
        )

    def _discretize_vector_source(
        self,
        sd: pp.Grid,
        subcell_topology: pp.fvutils.SubcellTopology,
        bound_exclusion: pp.fvutils.ExcludeBoundaries,
        darcy_igrad: sps.spmatrix,
        dist_cell_igrad: sps.spmatrix,
        nk_grad_all: sps.spmatrix,
        nk_grad_paired: sps.spmatrix,
    ) -> tuple[sps.spmatrix, sps.spmatrix]:


        num_subfno = subcell_topology.num_subfno
        num_subfno_unique = subcell_topology.subfno_unique.size


        vals = np.ones(num_subfno_unique)
        I_subfno = sps.dia_matrix(
            (vals, 0), shape=(num_subfno_unique, num_subfno_unique)
        )

        flux_eq_map_internal_neumann = bound_exclusion.exclude_robin_dirichlet(I_subfno)
        if bound_exclusion.any_rob:
            flux_eq_map_robin = bound_exclusion.keep_robin(I_subfno)

            flux_eq_map = sps.vstack([flux_eq_map_internal_neumann, flux_eq_map_robin])
        else:
            flux_eq_map = flux_eq_map_internal_neumann

        num_dir_subface = (
            bound_exclusion.exclude_neu_rob.shape[1]
            - bound_exclusion.exclude_neu_rob.shape[0]
        )
        num_zeros = num_subfno - num_dir_subface
        new_shape = (flux_eq_map.shape[0] + num_zeros, flux_eq_map.shape[1])
        flux_eq_map.resize(new_shape)
        rhs_map = -flux_eq_map

        prod = rhs_map * nk_grad_paired
        vector_source_jumps = -darcy_igrad * prod
        vector_source_bound = -dist_cell_igrad * prod


        map_unique_subfno = sps.coo_matrix(
            (
                np.ones(num_subfno_unique),
                (subcell_topology.subfno_unique, subcell_topology.unique_subfno),
            ),
            shape=(subcell_topology.num_subfno_unique, subcell_topology.fno.size),
        )

        vector_source_faces = map_unique_subfno * nk_grad_all

        return (vector_source_jumps + vector_source_faces, vector_source_bound)


    def _estimate_peak_memory(self, sd: pp.Grid) -> int:
        nd = sd.dim
        if nd == 0:
            return 0

        num_cell_nodes = sd.cell_nodes().sum(axis=1)

        num_grad_unknowns = nd * num_cell_nodes

        igrad_size = num_grad_unknowns.sum()

        num_sub_face = sd.face_nodes.sum()
        darcy_size = nd * num_sub_face

        nk_grad_size = 2 * nd * num_sub_face
        pr_cont_size = 2 * (nd + 1) * num_sub_face

        total_size = igrad_size + darcy_size + nk_grad_size + pr_cont_size

        return total_size

    def _block_diagonal_structure(
        self,
        sub_cell_index: np.ndarray,
        cell_node_blocks: np.ndarray,
        nno: np.ndarray,
        bound_exclusion: pp.fvutils.ExcludeBoundaries,
    ) -> tuple[sps.spmatrix, sps.spmatrix, np.ndarray]:
        nno_flux = bound_exclusion.exclude_robin_dirichlet(nno)
        nno_pressure = bound_exclusion.exclude_neumann_robin(nno)
        nno_rob = bound_exclusion.keep_robin(nno)

        node_occ = np.hstack((nno_flux, nno_rob, nno_pressure))
        sorted_ind = np.argsort(node_occ)
        sorted_nodes_rows = node_occ[sorted_ind]
        size_of_blocks = np.bincount(sorted_nodes_rows.astype("int64"))
        rows2blk_diag = sps.coo_matrix(
            (np.ones(sorted_nodes_rows.size), (np.arange(sorted_ind.size), sorted_ind))
        ).tocsr()

        sorted_nodes_cols = np.argsort(cell_node_blocks[1])
        subcind_nodes = sub_cell_index[::, sorted_nodes_cols].ravel("F")
        cols2blk_diag = sps.coo_matrix(
            (
                np.ones(sub_cell_index.size),
                (subcind_nodes, np.arange(sub_cell_index.size)),
            )
        ).tocsr()

        return rows2blk_diag, cols2blk_diag, size_of_blocks

    def _create_bound_rhs(
        self,
        bnd: pp.BoundaryCondition,
        bound_exclusion: pp.fvutils.ExcludeBoundaries,
        subcell_topology: pp.fvutils.SubcellTopology,
        sgn: np.ndarray,
        sd: pp.Grid,
        num_flux: int,
        num_rob: int,
        num_pr: int,
        subface_rhs: bool,
    ) -> sps.spmatrix:
        is_dir = np.logical_and(bnd.is_dir, np.logical_not(bnd.is_internal))
        is_neu = np.logical_or(bnd.is_neu, bnd.is_internal)
        is_rob = np.logical_and(bnd.is_rob, np.logical_not(bnd.is_internal))

        fno = subcell_topology.fno_unique
        num_neu = np.sum(is_neu)
        num_dir = np.sum(is_dir)
        if not num_rob == np.sum(is_rob):
            raise AssertionError()

        num_bound = num_neu + num_dir + num_rob

        neu_ind = np.argwhere(
            bound_exclusion.exclude_robin_dirichlet(is_neu.astype("int64"))
        ).ravel("F")
        if bound_exclusion.any_rob:
            rob_ind = np.argwhere(
                bound_exclusion.keep_robin(is_rob.astype("int64"))
            ).ravel("F")
            neu_rob_ind = np.argwhere(
                bound_exclusion.exclude_dirichlet((is_rob + is_neu).astype("int64"))
            ).ravel("F")
        else:
            rob_ind = np.array([], dtype=np.int64)
            neu_rob_ind = neu_ind

        neu_ind_all = np.argwhere(is_neu.astype("int")).ravel("F")
        rob_ind_all = np.argwhere(is_rob.astype("int")).ravel("F")
        dir_ind_all = np.argwhere(is_dir.astype("int")).ravel("F")
        num_face_nodes = np.diff(sd.face_nodes.indptr)

        if rob_ind.size == 0:
            neu_rob_ind = neu_ind
        elif neu_ind.size == 0:
            neu_rob_ind = rob_ind + num_flux
        else:
            neu_rob_ind = np.hstack((neu_ind, rob_ind + num_flux))
        neu_rob_ind_all = np.hstack((neu_ind_all, rob_ind_all))

        if subface_rhs:
            scaled_sgn = -1 * np.ones(neu_rob_ind_all.size)
        else:
            scaled_sgn = -1 / num_face_nodes[fno[neu_rob_ind_all]]

        if neu_rob_ind.size > 0:
            rows = neu_rob_ind
            cols = np.arange(neu_rob_ind.size)
            data = scaled_sgn
        else:
            rows = np.array([], dtype=int)
            cols = np.array([], dtype=int)
            data = np.array([], dtype=int)

        dir_ind = np.argwhere(
            bound_exclusion.exclude_neumann_robin(is_dir.astype("int64"))
        ).ravel("F")
        if dir_ind.size > 0:
            rows = np.hstack((rows, num_flux + num_rob + dir_ind))
            cols = np.hstack((cols, num_neu + num_rob + np.arange(dir_ind.size)))
            data = np.hstack((data, sgn[dir_ind_all]))
        else:
            pass

        if neu_rob_ind.size > 0 and dir_ind.size > 0:
            neu_rob_dir_ind = np.hstack([neu_rob_ind_all, dir_ind_all]).ravel("F")
        elif neu_rob_ind.size > 0:
            neu_rob_dir_ind = neu_rob_ind_all
        elif dir_ind.size > 0:
            neu_rob_dir_ind = dir_ind_all
        elif num_bound == 0:
            neu_rob_dir_ind = neu_rob_ind
        else:
            raise ValueError("Boundary values should be either Dirichlet or " "Neumann")

        num_subfno = subcell_topology.num_subfno_unique

        bnd_2_all_hf = sps.coo_matrix(
            (np.ones(num_bound), (np.arange(num_bound), neu_rob_dir_ind)),
            shape=(num_bound, num_subfno),
        )
        mat = sps.coo_matrix(
            (data, (rows, cols)), shape=(num_flux + num_rob + num_pr, num_bound)
        )
        rhs_bound = mat * bnd_2_all_hf

        return rhs_bound.tocsr()

    def _bc_for_subgrid(
        self,
        bc: pp.BoundaryCondition,
        sub_sd: pp.Grid,
        face_map: np.ndarray,
        full_grid: pp.Grid,
    ) -> pp.BoundaryCondition:

        sub_bc = pp.BoundaryCondition(sub_sd)

        neu_condition_on_interior = np.setdiff1d(
            np.where(bc.is_neu), full_grid.get_all_boundary_faces()
        )
        if neu_condition_on_interior.size > 0:
            hit = np.isin(face_map, neu_condition_on_interior)
            sub_bc.is_neu[hit] = True

        sub_bc.is_dir = bc.is_dir[face_map]
        sub_bc.is_rob = bc.is_rob[face_map]
        sub_bc.is_neu[sub_bc.is_dir + sub_bc.is_rob] = False

        sub_bc.robin_weight = bc.robin_weight[face_map]
        sub_bc.basis = bc.basis[face_map]

        return sub_bc

    def _constit_for_subgrid(
        self, K: pp.SecondOrderTensor, loc_cells: np.ndarray
    ) -> pp.SecondOrderTensor:
        loc_K = K.copy()
        loc_K.values = loc_K.values[::, ::, loc_cells]
        return loc_K


def reconstruct_presssure(
    sd: pp.Grid, subcell_topology, eta: Optional[float | np.ndarray] = None
) -> tuple[sps.spmatrix, sps.spmatrix]:

    if eta is None:
        eta = pp.fvutils.determine_eta(sd)

    D_g = pp.fvutils.compute_dist_face_cell(
        sd, subcell_topology, eta, return_paired=False
    )
    _, IC, counts = np.unique(
        subcell_topology.subfno, return_inverse=True, return_counts=True
    )

    avg_over_subfaces = sps.coo_matrix(
        (1 / counts[IC], (subcell_topology.subfno, subcell_topology.subhfno))
    ).tocsr()
    D_g = avg_over_subfaces * D_g
    D_g = D_g.tocsr()

    D_c = sps.coo_matrix(
        (1 / counts[IC], (subcell_topology.subfno, subcell_topology.cno))
    ).tocsr()

    return D_g, D_c
