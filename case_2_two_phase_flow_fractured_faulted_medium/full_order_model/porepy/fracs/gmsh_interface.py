from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Union

import gmsh
import numpy as np

__all__ = [
    "GmshData1d",
    "GmshData2d",
    "GmshData3d",
    "Tags",
    "PhysicalNames",
    "GmshWriter",
]


class Tags(Enum):
    NEUTRAL = 0

    DOMAIN_BOUNDARY_POINT = 1
    DOMAIN_BOUNDARY_LINE = 2
    DOMAIN_BOUNDARY_SURFACE = 3

    FRACTURE = 10

    AUXILIARY_LINE = 11
    AUXILIARY_PLANE = 12

    FRACTURE_TIP = 20

    FRACTURE_INTERSECTION_LINE = 21

    FRACTURE_BOUNDARY_LINE = 22

    FRACTURE_INTERSECTION_POINT = 30

    FRACTURE_CONSTRAINT_INTERSECTION_POINT = 31

    FRACTURE_BOUNDARY_POINT = 32


class PhysicalNames(Enum):
    DOMAIN = "DOMAIN"

    FRACTURE = "FRACTURE_"

    AUXILIARY_LINE = "AUXILIARY_LINE_"
    AUXILIARY_PLANE = "AUXILIARY_PLANE_"

    DOMAIN_BOUNDARY_POINT = "DOMAIN_BOUNDARY_POINT_"

    DOMAIN_BOUNDARY_LINE = "DOMAIN_BOUNDARY_LINE_"

    DOMAIN_BOUNDARY_SURFACE = "DOMAIN_BOUNDARY_SURFACE_"

    FRACTURE_TIP = "FRACTURE_TIP_"

    FRACTURE_BOUNDARY_LINE = "FRACTURE_BOUNDARY_LINE_"

    FRACTURE_INTERSECTION_LINE = "FRACTURE_INTERSECTION_LINE_"

    FRACTURE_INTERSECTION_POINT = "FRACTURE_INTERSECTION_POINT_"

    FRACTURE_BOUNDARY_POINT = "FRACTURE_BOUNDARY_POINT_"

    FRACTURE_CONSTRAINT_INTERSECTION_POINT = "FRACTURE_CONSTRAINT_INTERSECTION_POINT_"


def _tag_to_physical_name(tag: Union[int, Tags]) -> str:
    t = Tags(tag)
    for pn in PhysicalNames:
        if pn.name == t.name:
            return pn.value

    raise KeyError(f"Found no physical name corresponding to tag {tag}")


@dataclass
class _GmshData:
    pts: np.ndarray
    mesh_size: np.ndarray
    lines: np.ndarray
    physical_points: dict[int, Tags]
    physical_lines: dict[int, Tags]


@dataclass
class GmshData1d(_GmshData):
    dim: int = 1


@dataclass
class GmshData2d(_GmshData):
    dim: int = 2


@dataclass
class GmshData3d(_GmshData):
    polygons: list[np.ndarray]
    polygon_tags: dict[int, Tags]
    physical_surfaces: dict[int, Tags]
    lines_in_surface: list[list[int]]

    dim: int = 3


class GmshWriter:
    gmsh_initialized = False

    def __init__(self, data: Union[GmshData2d, GmshData3d]) -> None:
        self._dim = data.dim
        self._data = data

        self.define_geometry()


    def define_geometry(self) -> None:
        if not GmshWriter.gmsh_initialized:
            gmsh.initialize()
            GmshWriter.gmsh_initialized = True

        gmsh.option.setNumber("General.Verbosity", 3)

        self._point_tags = self._add_points()

        if self._dim == 1:
            raise NotImplementedError("1d geometries are not implemented")

        elif self._dim == 2:
            self._domain_tag = self._add_domain_2d()

            self._add_fractures_2d()

        else:

            inds = np.arange(self._data.lines.shape[1])

            if self._data.lines.shape[0] < 4:
                self._data.lines = np.vstack((self._data.lines, inds))

            self._line_tags = self._add_lines(inds, embed_in_domain=False)

            self._domain_tag = self._add_domain_3d()

            self._add_fractures_3d()

        gmsh.model.geo.synchronize()

    def generate(
        self,
        file_name: str,
        ndim: int = -1,
        write_geo: bool = False,
        clear_gmsh: bool = True,
        finalize: bool = True,
    ) -> None:
        if ndim == -1:
            ndim = self._dim
        if file_name[-4:] != ".msh":
            file_name = file_name + ".msh"
        if write_geo:
            fn = file_name[:-4] + ".geo_unrolled"
            gmsh.write(fn)

        for dim in range(1, ndim + 1):
            try:
                gmsh.model.mesh.generate(dim=dim)
            except Exception as exc:
                s = f"Gmsh meshing failed in dimension {dim}. Error message:\n"
                s += str(exc)
                raise exc
        gmsh.write(file_name)

        if clear_gmsh:
            gmsh.clear()
        if finalize:
            gmsh.finalize()
            GmshWriter.gmsh_initialized = False

    def _add_points(self) -> list[int]:
        point_tags = []
        for pi, sz in enumerate(self._data.mesh_size):

            if self._dim == 2:
                x, y = self._data.pts[:, pi]
                z = 0
            else:
                x, y, z = self._data.pts[:, pi]
            point_tags.append(gmsh.model.geo.addPoint(x, y, z, sz))

            if pi in self._data.physical_points:
                point_type = self._data.physical_points[pi]
                phys_name = _tag_to_physical_name(point_type) + str(pi)
                gmsh.model.geo.synchronize()
                ps = gmsh.model.addPhysicalGroup(0, [point_tags[-1]])
                gmsh.model.setPhysicalName(0, ps, phys_name)
        return point_tags



    def _add_fractures_2d(self) -> None:
        inds = np.argwhere(
            np.logical_or.reduce(
                (
                    self._data.lines[2] == Tags.FRACTURE.value,
                    self._data.lines[2] == Tags.AUXILIARY_LINE.value,
                )
            )
        ).ravel()
        self._frac_tags = self._add_lines(inds, embed_in_domain=True)

    def _add_fractures_3d(self) -> None:
        if not isinstance(self._data, GmshData3d):
            raise ValueError("Need 3d geometry to write fractures")

        indices_to_write = []
        for ind, tag in self._data.polygon_tags.items():
            if tag in (Tags.FRACTURE, Tags.AUXILIARY_PLANE):
                indices_to_write.append(ind)

        self._frac_tags = self._add_polygons_3d(indices_to_write, embed_in_domain=True)

    def _add_polygons_3d(self, inds: list, embed_in_domain: bool) -> list[int]:
        if not isinstance(self._data, GmshData3d):
            raise ValueError("Need 3d geometry to write polygons")

        if self._data.physical_surfaces is not None:
            phys_surf = self._data.physical_surfaces
        else:
            phys_surf = {}

        gmsh.model.geo.synchronize()

        line_dim = 1
        surf_dim = 2

        surf_tag = []

        to_phys_tags: list[tuple[int, str, list[int]]] = []

        for pi in inds:
            line_tags = []
            for line in self._data.polygons[0][pi]:
                line_tags.append(self._line_tags[line])

            loop_tag = gmsh.model.geo.addCurveLoop(line_tags, reorient=True)
            surf_tag.append(gmsh.model.geo.addPlaneSurface([loop_tag]))

            if pi in phys_surf:
                physical_name = _tag_to_physical_name(phys_surf[pi])
                to_phys_tags.append((pi, physical_name + str(pi), [surf_tag[-1]]))

        gmsh.model.geo.synchronize()

        for (pi, phys_name, tag) in to_phys_tags:
            ps = gmsh.model.addPhysicalGroup(surf_dim, tag)
            gmsh.model.setPhysicalName(surf_dim, ps, phys_name)

        if embed_in_domain:
            for tag in surf_tag:
                gmsh.model.mesh.embed(surf_dim, [tag], self._dim, self._domain_tag)

        gmsh.model.geo.synchronize()

        for tag_ind, pi in enumerate(inds):
            for li in self._data.lines_in_surface[pi]:
                gmsh.model.mesh.embed(
                    line_dim, [self._line_tags[li]], surf_dim, surf_tag[tag_ind]
                )

        return surf_tag

    def _add_lines(self, ind: np.ndarray, embed_in_domain: bool) -> list[int]:
        line_tags: list[int] = []

        if ind.size == 0:
            return line_tags

        lines = self._data.lines[:, ind]

        tag = lines[2]

        lines_id = lines[3, :]

        range_id = np.arange(np.amin(lines_id), np.amax(lines_id) + 1)

        line_dim = 1

        has_physical_lines = hasattr(self._data, "physical_lines")

        to_physical_group: list[tuple[int, str, list[int]]] = []

        for i in range_id:
            loc_tags = []
            for mask in np.flatnonzero(lines_id == i):
                p0 = self._point_tags[lines[0, mask]]
                p1 = self._point_tags[lines[1, mask]]
                loc_tags.append(gmsh.model.geo.addLine(p0, p1))
                physical_name = _tag_to_physical_name(tag[mask])

            line_tags += loc_tags

            if has_physical_lines and i in self._data.physical_lines:
                to_physical_group.append((i, physical_name, loc_tags))

        gmsh.model.geo.synchronize()

        for (i, physical_name, loc_tags) in to_physical_group:
            phys_group = gmsh.model.addPhysicalGroup(line_dim, loc_tags)
            gmsh.model.setPhysicalName(line_dim, phys_group, f"{physical_name}{i}")

        if embed_in_domain:
            gmsh.model.mesh.embed(line_dim, line_tags, self._dim, self._domain_tag)

        return line_tags

    def _add_domain_2d(self) -> int:
        bound_line_ind = np.argwhere(
            self._data.lines[2] == Tags.DOMAIN_BOUNDARY_LINE.value
        ).ravel()

        bound_line_tags = self._add_lines(bound_line_ind, embed_in_domain=False)

        self._bound_line_tags = bound_line_tags

        loop_tag = gmsh.model.geo.addCurveLoop(bound_line_tags, reorient=True)
        domain_tag = gmsh.model.geo.addPlaneSurface([loop_tag])

        gmsh.model.geo.synchronize()
        phys_group = gmsh.model.addPhysicalGroup(2, [domain_tag])
        gmsh.model.setPhysicalName(2, phys_group, PhysicalNames.DOMAIN.value)
        return domain_tag

    def _add_domain_3d(self) -> int:
        if not isinstance(self._data, GmshData3d):
            raise ValueError("Need 3d geometry to specify 3d domain")

        inds = []
        for i, tag in self._data.polygon_tags.items():
            if tag == Tags.DOMAIN_BOUNDARY_SURFACE:
                inds.append(i)

        bound_surf_tags = self._add_polygons_3d(inds, embed_in_domain=False)

        self._bound_surf_tags = bound_surf_tags

        loop_tag = gmsh.model.geo.addSurfaceLoop(bound_surf_tags)
        domain_tag = gmsh.model.geo.addVolume([loop_tag])
        gmsh.model.geo.synchronize()

        phys_group = gmsh.model.addPhysicalGroup(3, [domain_tag])
        gmsh.model.setPhysicalName(3, phys_group, PhysicalNames.DOMAIN.value)
        return domain_tag
