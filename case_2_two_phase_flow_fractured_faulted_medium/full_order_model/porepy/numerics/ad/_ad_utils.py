from __future__ import annotations

from abc import ABCMeta
from typing import Optional

import numpy as np
import scipy.sparse as sps

import porepy as pp

from . import operators





def wrap_discretization(
    obj,
    discr,
    subdomains: Optional[list[pp.Grid]] = None,
    interfaces: Optional[list[pp.MortarGrid]] = None,
    mat_dict_key: Optional[str] = None,
    mat_dict_grids=None,
):


    if subdomains is None:
        assert isinstance(interfaces, list)
    else:
        assert isinstance(subdomains, list)
        assert interfaces is None

    key_set = []

    if mat_dict_key is None:
        mat_dict_key = discr.keyword

    if mat_dict_grids is None:
        if interfaces is None:
            mat_dict_grids = subdomains
        else:
            mat_dict_grids = interfaces

    for s in dir(discr):
        if s.endswith("_matrix_key"):
            key = s[:-11]
            key_set.append(key)

    for key in key_set:
        op = MergedOperator(
            discr, key, mat_dict_key, mat_dict_grids, subdomains, interfaces
        )


        setattr(op, "keyword", mat_dict_key)
        setattr(obj, key, op)


def uniquify_discretization_list(
    all_discr: list[MergedOperator],
) -> dict[pp.discretization_type, list[pp.GridLike]]:
    unique_discr_grids: dict[pp.discretization_type, list[pp.GridLike]] = dict()

    cls_obj_map: dict[ABCMeta, pp.discretization_type] = {}
    cls_key_covered = []
    for discr in all_discr:
        cls = discr.discr.__class__
        param_keyword = discr.keyword

        key = (cls, param_keyword)

        if key in cls_key_covered:
            d = cls_obj_map[cls]
            for g in discr.subdomains:
                if g not in unique_discr_grids[d]:
                    unique_discr_grids[d].append(g)
            for e in discr.interfaces:
                if e not in unique_discr_grids[d]:
                    unique_discr_grids[d].append(e)
        else:
            cls_obj_map[cls] = discr.discr
            cls_key_covered.append(key)

            grid_likes = discr.subdomains.copy() + discr.interfaces.copy()
            unique_discr_grids[discr.discr] = grid_likes

    return unique_discr_grids


def discretize_from_list(
    discretizations: dict,
    mdg: pp.MixedDimensionalGrid,
) -> None:

    for discr in discretizations:


        for g in discretizations[discr]:
            if isinstance(g, pp.MortarGrid):
                data = mdg.interface_data(g)
                g_primary, g_secondary = mdg.interface_to_subdomain_pair(g)
                d_primary = mdg.subdomain_data(g_primary)
                d_secondary = mdg.subdomain_data(g_secondary)
                discr.discretize(
                    g_primary, g_secondary, g, d_primary, d_secondary, data
                )
            else:
                data = mdg.subdomain_data(g)
                try:
                    discr.discretize(g, data)
                except NotImplementedError:
                    pass


class MergedOperator(operators.Operator):
    def __init__(
        self,
        discr: pp.discretization_type,
        key: str,
        mat_dict_key: str,
        mat_dict_grids,
        subdomains: Optional[list[pp.Grid]] = None,
        interfaces: Optional[list[pp.MortarGrid]] = None,
    ) -> None:
        name = discr.__class__.__name__
        super().__init__(name=name)

        self.key = key
        self.discr = discr
        if subdomains is None:
            assert isinstance(interfaces, list)
            self.subdomains = []
            self.interfaces = list(interfaces)
        else:
            assert isinstance(subdomains, list)
            assert interfaces is None
            self.subdomains = list(subdomains)
            self.interfaces = []

        self.mat_dict_key = mat_dict_key
        self.mat_dict_grids = mat_dict_grids

        self.keyword: Optional[str] = None

    def __repr__(self) -> str:
        if len(self.interfaces) == 0:
            s = f"Operator with key {self.key} defined on {len(self.subdomains)} subdomains"
        else:
            s = f"Operator with key {self.key} defined on {len(self.interfaces)} edges"
        return s

    def __str__(self) -> str:
        return f"{self._name}({self.mat_dict_key}).{self.key}"

    def parse(self, mdg):
        mat = []

        if len(self.mat_dict_grids) == 0:
            return sps.csc_matrix((0, 0))

        for g in self.mat_dict_grids:
            if isinstance(g, pp.MortarGrid):
                data = mdg.interface_data(g)
            else:
                data = mdg.subdomain_data(g)

            mat_dict: dict[str, sps.spmatrix] = data[pp.DISCRETIZATION_MATRICES][
                self.mat_dict_key
            ]

            key = self.key
            mat_key = getattr(self.discr, key + "_matrix_key")
            mat.append(mat_dict[mat_key])

        if all([isinstance(m, np.ndarray) for m in mat]):
            if all([m.ndim == 1 for m in mat]):
                return np.hstack(mat)
            elif all([m.ndim == 2 for m in mat]):
                if all([m.shape[0] == 1 for m in mat]):
                    return np.hstack(mat).ravel()

                elif all([m.shape[1] == 1 for m in mat]):
                    return np.vstack(mat).ravel()
            else:
                raise NotImplementedError("")
        else:
            return sps.block_diag(mat, format="csr")
