from __future__ import annotations

import copy
import logging
import time
from typing import Optional, Tuple

import numpy as np

import porepy as pp
import porepy.fracs.simplex
from porepy.fracs import tools
from porepy.fracs.line_fracture import LineFracture
from porepy.fracs.utils import linefractures_to_pts_edges

from .gmsh_interface import GmshData2d, GmshWriter
from .gmsh_interface import Tags as GmshInterfaceTags


logger = logging.getLogger(__name__)


class FractureNetwork2d:
    def __init__(
        self,
        fractures: Optional[list[LineFracture]] = None,
        domain: Optional[pp.Domain] = None,
        tol: float = 1e-8,
    ) -> None:
        self._pts: np.ndarray

        self._edges: np.ndarray

        self.tol = tol

        self.fractures = [] if fractures is None else fractures
        if fractures is not None and len(fractures) > 0:
            self._pts, self._edges = linefractures_to_pts_edges(
                self.fractures, self.tol
            )
        else:
            self._pts = np.zeros((2, 0))
            self._edges = np.zeros((2, 0), dtype=int)

        self.domain: pp.Domain | None = domain

        self.tags: dict[int | str, np.ndarray] = dict()
        for i, f in enumerate(self.fractures):
            f.set_index(i)

        self.bounding_box_imposed: bool = False

        self._decomposition: dict = dict()

        if self.fractures is not None:
            logger.info("Generated empty fracture set")
        elif self._pts is not None and self._edges is not None:
            logger.info(f"Generated a fracture set with {self.num_frac()} fractures")
            if self._pts.size > 0:
                logger.info(
                    f"Minimum point coordinates x: {self._pts[0].min():.2f}, \
                        y: {self._pts[1].min():.2f}",
                )
                logger.info(
                    f"Maximum point coordinates x: {self._pts[0].max():.2f}, \
                        y: {self._pts[1].max():.2f}",
                )
        else:
            raise ValueError(
                "Specify both points and connections for a 2d fracture network."
            )
        if domain is not None:
            logger.info(f"Domain specification : {str(domain)}")


    def mesh(
        self,
        mesh_args,
        tol: Optional[float] = None,
        do_snap: bool = True,
        constraints: Optional[np.ndarray] = None,
        file_name: Optional[str] = None,
        dfn: bool = False,
        tags_to_transfer: Optional[list[str]] = None,
        remove_small_fractures: bool = False,
        write_geo: bool = True,
        finalize_gmsh: bool = True,
        clear_gmsh: bool = False,
        **kwargs,
    ) -> pp.MixedDimensionalGrid:

        if file_name is None:
            file_name = "gmsh_frac_file.msh"
        if constraints is None:
            constraints = np.empty(0, dtype=int)
        else:
            constraints = np.atleast_1d(constraints)
        assert isinstance(constraints, np.ndarray)

        gmsh_repr = self.prepare_for_gmsh(
            mesh_args, tol, do_snap, constraints, dfn, remove_small_fractures
        )
        gmsh_writer = GmshWriter(gmsh_repr)

        ndim = 2 - int(dfn)

        gmsh_writer.generate(
            file_name,
            ndim,
            write_geo=write_geo,
            finalize=finalize_gmsh,
            clear_gmsh=clear_gmsh,
        )

        if dfn:
            subdomains = porepy.fracs.simplex.line_grid_from_gmsh(
                file_name, constraints=constraints
            )
        else:
            subdomains = porepy.fracs.simplex.triangle_grid_from_gmsh(
                file_name, constraints=constraints
            )

        if tags_to_transfer:
            frac = np.setdiff1d(
                np.arange(self._edges.shape[1]), constraints, assume_unique=True
            )
            for idg, g in enumerate(subdomains[1 - int(dfn)]):
                for key in np.atleast_1d(tags_to_transfer):
                    if key not in g.tags:
                        g.tags[key] = self.tags[key][frac][idg]

        return pp.meshing.subdomains_to_mdg(subdomains, **kwargs)

    def prepare_for_gmsh(
        self,
        mesh_args: dict,
        tol: Optional[float] = None,
        do_snap: bool = True,
        constraints: Optional[np.ndarray] = None,
        dfn: bool = False,
        remove_small_fractures: bool = False,
    ) -> GmshData2d:

        if tol is None:
            tol = self.tol

        if constraints is None:
            constraints = np.empty(0, dtype=int)
        else:
            constraints = np.atleast_1d(constraints)
        assert isinstance(constraints, np.ndarray)
        constraints = np.sort(constraints)

        p = self._pts
        e = self._edges

        num_edge_orig = e.shape[1]

        if do_snap and p is not None and p.size > 0:
            p, _ = self._snap_fracture_set(p, snap_tol=tol)

        self._pts = p

        if remove_small_fractures:
            to_delete = np.where(self.length() < tol)[0]
            self._edges = np.delete(self._edges, to_delete, axis=1)

            for key, value in self.tags.items():
                self.tags[key] = np.delete(value, to_delete)

        if not self.bounding_box_imposed:
            edges_kept, edges_deleted = self.impose_external_boundary(
                self.domain, add_domain_edges=not dfn
            )
            to_delete = np.where(np.isin(constraints, edges_deleted))[0]

            adjustment = np.zeros(num_edge_orig, dtype=int)
            adjustment[edges_deleted] = -1

            num_occ = np.bincount(edges_kept, minlength=adjustment.size)

            assert np.all(num_occ[constraints] < 2)

            adjustment += np.clip(num_occ - 1, 0, None)

            constraints += np.cumsum(adjustment)[constraints]

            constraints = np.delete(constraints, to_delete)


        if do_snap:
            self._snap_to_boundary(snap_tol=tol)

        to_delete = self._edges_overlapping_boundary(tol)
        self._edges = np.delete(self._edges, to_delete, axis=1)

        new_pts_id = self._remove_orphan_pts()
        self._decomposition["domain_boundary_points"] = new_pts_id[
            self._decomposition["domain_boundary_points"]
        ]

        self._pts, _, old_2_new = pp.utils.setmembership.uniquify_point_set(
            self._pts, tol=self.tol
        )
        self._edges = old_2_new[self._edges]
        self._decomposition["domain_boundary_points"] = old_2_new[
            self._decomposition["domain_boundary_points"]
        ]

        index_map = np.where(np.logical_not(to_delete))[0]
        mapped_constraints = np.arange(index_map.size)[np.in1d(index_map, constraints)]

        for key, value in self.tags.items():
            self.tags[key] = np.delete(value, to_delete)

        self._find_and_split_intersections(mapped_constraints)
        if not dfn:
            self._insert_auxiliary_points(**mesh_args)
        else:
            self._set_mesh_size_without_auxiliary_points(**mesh_args)


        decomp = self._decomposition

        edges = decomp["edges"]
        edge_types = edges[2]

        phys_line_tags: dict[int, GmshInterfaceTags] = {}

        for ei, tag in enumerate(edge_types):
            if tag in (
                GmshInterfaceTags.FRACTURE.value,
                GmshInterfaceTags.DOMAIN_BOUNDARY_LINE.value,
                GmshInterfaceTags.AUXILIARY_LINE.value,
            ):
                phys_line_tags[ei] = GmshInterfaceTags(tag)

        phys_point_tags: dict[int, GmshInterfaceTags] = {
            i: GmshInterfaceTags.FRACTURE_INTERSECTION_POINT
            for i in decomp["intersections"]
        }

        point_on_boundary = edges[
            :2, edge_types == GmshInterfaceTags.DOMAIN_BOUNDARY_LINE.value
        ].ravel()
        phys_point_tags.update(
            {pi: GmshInterfaceTags.DOMAIN_BOUNDARY_POINT for pi in point_on_boundary}
        )

        point_on_fracture = edges[
            :2, edge_types == GmshInterfaceTags.FRACTURE.value
        ].ravel()
        fracture_boundary_points = np.intersect1d(point_on_fracture, point_on_boundary)
        phys_point_tags.update(
            {
                pi: GmshInterfaceTags.FRACTURE_BOUNDARY_POINT
                for pi in fracture_boundary_points
            }
        )

        data = GmshData2d(
            pts=decomp["points"],
            mesh_size=decomp["mesh_size"],
            lines=edges,
            physical_points=phys_point_tags,
            physical_lines=phys_line_tags,
        )
        return data

    def _find_and_split_intersections(self, constraints: np.ndarray) -> None:
        points = self._pts
        edges = self._edges

        if not np.all(np.diff(edges[:2], axis=0) != 0):
            raise ValueError("Found a point edge in splitting of edges")

        tags = np.zeros((2, edges.shape[1]), dtype=int)

        tags[0][
            np.logical_not(self.tags["boundary"])
        ] = GmshInterfaceTags.FRACTURE.value
        tags[0][self.tags["boundary"]] = GmshInterfaceTags.DOMAIN_BOUNDARY_LINE.value
        tags[0][constraints] = GmshInterfaceTags.AUXILIARY_LINE.value

        tags[1] = np.arange(edges.shape[1])

        edges = np.vstack((edges, tags))

        pts_all, _, old_2_new = pp.utils.setmembership.uniquify_point_set(
            points, tol=self.tol
        )
        edges[:2] = old_2_new[edges[:2]]
        to_remove = np.where(edges[0, :] == edges[1, :])[0]
        lines = np.delete(edges, to_remove, axis=1)

        self._decomposition["domain_boundary_points"] = old_2_new[
            self._decomposition["domain_boundary_points"]
        ]

        li = np.sort(lines[:2], axis=0)
        _, new_2_old, old_2_new = pp.utils.setmembership.unique_columns_tol(
            li, tol=self.tol
        )
        lines = lines[:, new_2_old]

        if not np.all(np.diff(lines[:2], axis=0) != 0):
            raise ValueError(
                "Found a point edge in splitting of edges after merging points"
            )

        logger.info("Remove edge crossings")
        tm = time.time()

        pts_split, lines_split, *_ = pp.intersections.split_intersecting_segments_2d(
            pts_all, lines, tol=self.tol
        )
        logger.info("Done. Elapsed time " + str(time.time() - tm))

        pts_split, _, old_2_new = pp.utils.setmembership.uniquify_point_set(
            pts_split, tol=self.tol
        )
        lines_split[:2] = old_2_new[lines_split[:2]]
        to_remove = np.where(lines[0, :] == lines[1, :])[0]
        lines = np.delete(lines, to_remove, axis=1)

        self._decomposition["domain_boundary_points"] = old_2_new[
            self._decomposition["domain_boundary_points"]
        ]

        remove_line_ind = np.where(np.diff(lines_split[:2], axis=0)[0] == 0)[0]
        lines_split = np.delete(lines_split, remove_line_ind, axis=1)


        intersections = self._find_intersection_points(lines_split)

        self._decomposition.update(
            {
                "points": pts_split,
                "edges": lines_split,
                "intersections": intersections,
                "domain": self.domain,
            }
        )

    def _find_intersection_points(self, lines: np.ndarray) -> np.ndarray:
        frac_id = np.ravel(lines[:2, lines[2] == GmshInterfaceTags.FRACTURE.value])
        _, frac_ia, frac_count = np.unique(frac_id, True, False, True)

        aux_id = np.logical_or(
            lines[2] == GmshInterfaceTags.AUXILIARY_LINE.value,
            lines[2] == GmshInterfaceTags.DOMAIN_BOUNDARY_LINE.value,
        )
        if np.any(aux_id):
            aux_id = np.ravel(lines[:2, aux_id])
            _, aux_ia, aux_count = np.unique(aux_id, True, False, True)

            for a in aux_id[aux_ia[aux_count > 1]]:
                frac_count[frac_id[frac_ia] == a] -= 1

        return frac_id[frac_ia[frac_count > 1]]

    def _insert_auxiliary_points(
        self,
        mesh_size_frac: Optional[float] = None,
        mesh_size_bound: Optional[float] = None,
        mesh_size_min: Optional[float] = None,
    ) -> None:
        logger.info("Determine mesh size")
        tm = time.time()

        p = self._decomposition["points"]
        lines = self._decomposition["edges"]
        boundary_pt_ind = self._decomposition["domain_boundary_points"]

        mesh_size, pts_split, lines = tools.determine_mesh_size(
            p,
            boundary_pt_ind,
            lines,
            mesh_size_frac=mesh_size_frac,
            mesh_size_bound=mesh_size_bound,
            mesh_size_min=mesh_size_min,
        )

        logger.info("Done. Elapsed time " + str(time.time() - tm))

        self._decomposition["points"] = pts_split
        self._decomposition["edges"] = lines
        self._decomposition["mesh_size"] = mesh_size

    def _set_mesh_size_without_auxiliary_points(
        self,
        mesh_size_frac: Optional[float] = None,
        mesh_size_bound: Optional[float] = None,
        mesh_size_min: Optional[float] = None,
    ) -> None:
        logger.info("Determine mesh size")
        tm = time.time()

        boundary_pt_ind = self._decomposition["domain_boundary_points"]
        num_pts = self._decomposition["points"].shape[1]

        val = 1.0

        if mesh_size_frac is not None:
            val = mesh_size_frac
        vals = val * np.ones(num_pts)
        if mesh_size_bound is not None:
            vals[boundary_pt_ind] = mesh_size_bound
        logger.info("Done. Elapsed time " + str(time.time() - tm))
        self._decomposition["mesh_size"] = vals

    def impose_external_boundary(
        self,
        domain: Optional[pp.Domain] = None,
        add_domain_edges: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:

        if domain is None:
            if len(self.fractures) == 0:
                raise ValueError("No fractures given, domain cannot be imposed.")
            x_pts = []
            y_pts = []
            for frac in self.fractures:
                x_pts.append(frac.pts[0][0])
                x_pts.append(frac.pts[0][1])
                y_pts.append(frac.pts[1][0])
                y_pts.append(frac.pts[1][1])
            x_min = np.min(np.asarray(x_pts)) - 10 * self.tol
            x_max = np.max(np.asarray(x_pts)) + 10 * self.tol
            y_min = np.min(np.asarray(y_pts)) - 10 * self.tol
            y_max = np.max(np.asarray(y_pts)) + 10 * self.tol
        else:
            x_min = domain.bounding_box["xmin"]
            x_max = domain.bounding_box["xmax"]
            y_min = domain.bounding_box["ymin"]
            y_max = domain.bounding_box["ymax"]

        dom_p = np.array([[x_min, x_max, x_max, x_min], [y_min, y_min, y_max, y_max]])
        dom_lines = np.array([[0, 1], [1, 2], [2, 3], [3, 0]]).T

        p, e, edges_kept = pp.constrain_geometry.lines_by_polygon(
            dom_p, self._pts, self._edges
        )

        _, _, n2o = pp.utils.setmembership.uniquify_point_set(p, self.tol)
        reduced_edges = n2o[e]
        not_point_edge = np.diff(reduced_edges, axis=0).ravel() != 0

        e = e[:, not_point_edge]
        edges_kept = edges_kept[not_point_edge]

        edges_deleted = np.setdiff1d(np.arange(self._edges.shape[1]), edges_kept)

        boundary_tags = self.tags.get("boundary", np.zeros(e.shape[1], dtype=bool))

        if add_domain_edges:
            num_p = p.shape[1]
            self._edges = np.hstack((e, dom_lines + num_p))
            self._pts = np.hstack((p, dom_p))
            for key, value in self.tags.items():
                self.tags[key] = np.hstack(
                    (
                        value[edges_kept],
                        GmshInterfaceTags.DOMAIN_BOUNDARY_LINE.value
                        * np.ones(dom_lines.shape[1], dtype=int),
                    )
                )

            new_boundary_tags = np.hstack(
                [boundary_tags, np.ones(dom_lines.shape[1], bool)]
            )
            self.tags["boundary"] = np.array(new_boundary_tags)

            self._decomposition["domain_boundary_points"] = num_p + np.arange(
                dom_p.shape[1], dtype=int
            )
        else:
            self.tags["boundary"] = boundary_tags
            self._decomposition["domain_boundary_points"] = np.empty(0, dtype=int)
            self._edges = e
            self._pts = p

        self.bounding_box_imposed = True
        return edges_kept, edges_deleted

    def _snap_fracture_set(
        self,
        pts: np.ndarray,
        snap_tol: float,
        termination_tol: float = 1e-2,
        max_iter: int = 100,
    ) -> Tuple[np.ndarray, bool]:
        pts_orig = pts.copy()
        edges = self._edges
        counter = 0
        while counter < max_iter:
            pn = pp.constrain_geometry.snap_points_to_segments(pts, edges, tol=snap_tol)
            diff = np.max(np.abs(pn - pts))
            logger.debug("Iteration " + str(counter) + ", max difference" + str(diff))
            pts = pn
            if diff < termination_tol:
                break
            counter += 1

        if counter < max_iter:
            logger.info(
                "Fracture snapping converged after " + str(counter) + " iterations"
            )
            logger.info("Maximum modification " + str(np.max(np.abs(pts - pts_orig))))
            return pts, True
        else:
            logger.warning("Fracture snapping failed to converge")
            logger.warning("Residual: " + str(diff))
            return pts, False

    def _snap_to_boundary(self, snap_tol: float):
        is_bound = self.tags["boundary"]
        interior_edges = self._edges[:2, np.logical_not(is_bound)]
        interior_pt_ind = np.unique(interior_edges)
        bound_edges = self._edges[:2, is_bound]

        snapped_pts = pp.constrain_geometry.snap_points_to_segments(
            self._pts, bound_edges, snap_tol, p_to_snap=self._pts[:, interior_pt_ind]
        )

        self._pts[:, interior_pt_ind] = snapped_pts

    def _edges_overlapping_boundary(self, tol: float):
        is_bound = self.tags["boundary"]
        is_internal = np.logical_not(is_bound)

        start_bound_pts = self._pts[:, self._edges[0, is_bound]]
        end_bound_pts = self._pts[:, self._edges[1, is_bound]]

        overlap = np.zeros(self._edges.shape[1], dtype=bool)
        for ind in np.where(is_internal)[0]:
            start = self._pts[:, self._edges[0, ind]]
            end = self._pts[:, self._edges[1, ind]]
            overlap[ind] = pp.distances.segment_overlap_segment_set(
                start, end, start_bound_pts, end_bound_pts, tol=tol
            )

        return overlap





    def copy(self) -> "pp.FractureNetwork2d":
        if len(self.fractures) == 0:
            fractures_new = None
        else:
            fractures_new = copy.deepcopy(self.fractures)

        domain = self.domain
        if domain is not None:
            if domain.is_boxed:
                box = copy.deepcopy(domain.bounding_box)
                domain = pp.Domain(bounding_box=box)
            else:
                polytope = domain.polytope.copy()
                domain = pp.Domain(polytope=polytope)

        fn = FractureNetwork2d(fractures_new, domain, self.tol)
        fn.tags = self.tags.copy()

        return fn






    def num_frac(self):
        return self._edges.shape[1]

    def _remove_orphan_pts(self):
        pts_id = np.unique(self._edges)
        all_pts_id = np.arange(self._pts.shape[1])

        to_keep = np.ones(all_pts_id.size, dtype=bool)
        to_keep[np.setdiff1d(all_pts_id, pts_id, assume_unique=True)] = False

        new_pts_id = -np.ones(all_pts_id.size, dtype=int)
        new_pts_id[to_keep] = np.arange(pts_id.size)

        self._edges = new_pts_id[self._edges]
        self._pts = self._pts[:, pts_id]

        return new_pts_id


    def end_points(self, fi=None):
        if fi is None:
            fi = np.arange(self.num_frac())

        p = self._pts[:, self._edges[1, fi]]
        if p.size == 2:
            p = p.reshape((-1, 1))
        return p


    def length(self, fi=None):
        if fi is None:
            fi = np.arange(self.num_frac())
        fi = np.asarray(fi)

        norm = lambda e0, e1: np.linalg.norm(self._pts[:, e0] - self._pts[:, e1])
        length = np.array([norm(e[0], e[1]) for e in self._edges.T])

        tot_l = lambda f: np.sum(length[np.isin(fi, f)])
        return np.array([tot_l(f) for f in np.unique(fi)])

    def orientation(self, fi=None):
        if fi is None:
            fi = np.arange(self.num_frac())
        fi = np.asarray(fi)

        alpha = lambda e0, e1: np.arctan2(
            self._pts[1, e0] - self._pts[1, e1], self._pts[0, e0] - self._pts[0, e1]
        )
        a = np.array([alpha(e[0], e[1]) for e in self._edges.T])

        mean_alpha = lambda f: np.mean(a[np.isin(fi, f)])
        mean_a = np.array([mean_alpha(f) for f in np.unique(fi)])

        mask = mean_a < 0
        mean_a[mask] = np.pi - np.abs(mean_a[mask])
        mean_a[mean_a > np.pi] -= np.pi

        return mean_a






    def __str__(self):
        s = (
            f"Two-dimensional fracture network with {str(self.num_frac())} line "
            f"fractures.\n"
        )
        if self.domain is not None:
            s += f"The domain is a {(str(self.domain)).lower()}"
        return s

    def __repr__(self):
        return self.__str__()
