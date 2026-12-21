from __future__ import annotations

from typing import Callable, Union

import numpy as np

import porepy as pp


number = pp.number
Scalar = pp.ad.Scalar


class DimensionReduction:
    nd: int
    solid: pp.SolidConstants
    interfaces_to_subdomains: Callable[[list[pp.MortarGrid]], list[pp.Grid]]
    mdg: pp.MixedDimensionalGrid
    is_well: Callable[[pp.Grid | pp.MortarGrid], bool]

    def grid_aperture(self, grid: pp.Grid) -> np.ndarray:
        aperture = np.ones(grid.num_cells)
        if grid.dim < self.nd:
            if self.is_well(grid):
                aperture *= self.solid.well_radius()
            else:
                aperture = self.solid.residual_aperture() * aperture
        return aperture

    def aperture(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        if len(subdomains) == 0:
            return pp.wrap_as_ad_array(0, size=0)
        projection = pp.ad.SubdomainProjections(subdomains, dim=1)


        for i, sd in enumerate(subdomains):
            a_loc = pp.wrap_as_ad_array(self.grid_aperture(sd))
            a_glob = projection.cell_prolongation([sd]) @ a_loc
            if i == 0:
                apertures = a_glob
            else:
                apertures += a_glob
        apertures.set_name("aperture")

        return apertures

    def specific_volume(
        self, grids: Union[list[pp.Grid], list[pp.MortarGrid]]
    ) -> pp.ad.Operator:
        if len(grids) == 0:
            return pp.wrap_as_ad_array(0, size=0)

        if isinstance(grids[0], pp.MortarGrid):
            assert all(isinstance(g, pp.MortarGrid) for g in grids), "Mixed grids"

            interfaces: list[pp.MortarGrid] = [
                g for g in grids if isinstance(g, pp.MortarGrid)
            ]
            neighbor_sds = self.interfaces_to_subdomains(interfaces)
            projection = pp.ad.MortarProjections(self.mdg, neighbor_sds, interfaces)
            codim = interfaces[0].codim
            assert all(intf.codim == codim for intf in interfaces)
            if codim == 1:
                trace = pp.ad.Trace(neighbor_sds)
                v_h = trace.trace @ self.specific_volume(neighbor_sds)
            else:
                v_h = self.specific_volume(neighbor_sds)
            v = projection.primary_to_mortar_avg @ v_h
            v.set_name("specific_volume")
            return v

        assert all(isinstance(g, pp.Grid) for g in grids), "Mixed grids"
        subdomains: list[pp.Grid] = [g for g in grids if isinstance(g, pp.Grid)]
        subdomain_projection = pp.ad.SubdomainProjections(subdomains, dim=1)
        v: pp.ad.Operator = None

        for dim in range(self.nd, -1, -1):
            sd_dim = [sd for sd in subdomains if sd.dim == dim]
            if len(sd_dim) == 0:
                continue
            a_loc = self.aperture(sd_dim)
            v_loc = a_loc ** Scalar(self.nd - dim)
            v_glob = subdomain_projection.cell_prolongation(sd_dim) @ v_loc
            if v is None:
                v = v_glob
            else:
                v = v + v_glob

        v.set_name("specific_volume")

        return v
































































