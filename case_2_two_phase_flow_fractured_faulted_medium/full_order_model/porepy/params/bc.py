from __future__ import annotations

import warnings
from abc import ABC
from typing import Optional, Union

import numpy as np

import porepy as pp


class AbstractBoundaryCondition(ABC):
    is_neu: np.ndarray
    is_dir: np.ndarray

    def copy(self):
        bc = BoundaryCondition.__new__(BoundaryCondition)
        bc.bc_type = self.bc_type
        bc.is_neu = self.is_neu
        bc.is_dir = self.is_dir
        bc.is_rob = self.is_rob
        bc.basis = self.basis
        bc.robin_weight = self.robin_weight
        bc.num_faces = self.num_faces
        bc.dim = self.dim
        bc.is_internal = self.is_internal
        bc.bf = self.bf
        return bc



class BoundaryCondition(AbstractBoundaryCondition):
    def __init__(
        self,
        sd: pp.Grid,
        faces: Optional[np.ndarray] = None,
        cond: Optional[Union[list[str], str]] = None,
    ):

        self.num_faces: int = sd.num_faces
        self.dim: int = sd.dim - 1

        self.bc_type: str = "scalar"

        self.bf: np.ndarray = sd.get_all_boundary_faces()

        self.is_internal: np.ndarray = sd.tags["fracture_faces"]

        self.is_neu: np.ndarray = np.zeros(self.num_faces, dtype=bool)
        self.is_dir: np.ndarray = np.zeros(self.num_faces, dtype=bool)
        self.is_rob: np.ndarray = np.zeros(self.num_faces, dtype=bool)

        self.is_neu[self.bf] = True

        self.robin_weight: np.ndarray = np.ones(sd.num_faces)
        self.basis: np.ndarray = np.ones(sd.num_faces)

        if faces is not None:
            assert cond is not None
            if faces.dtype == bool:
                if faces.size != self.num_faces:
                    raise ValueError(
                        """When giving logical faces, the size of
                                        array must match number of faces"""
                    )
                faces = np.argwhere(faces)
            if not np.all(np.in1d(faces, self.bf)):
                raise ValueError(
                    "Give boundary condition only on the \
                                 boundary"
                )
            domain_boundary_and_tips = np.argwhere(
                np.logical_or(sd.tags["domain_boundary_faces"], sd.tags["tip_faces"])
            )
            if not np.all(np.in1d(faces, domain_boundary_and_tips)):
                warnings.warn(
                    "You are now specifying conditions on internal \
                              boundaries. Be very careful!"
                )
            if isinstance(cond, str):
                cond = [cond] * faces.size
            if faces.size != len(cond):
                raise ValueError("One BC per face")

            for ind in np.arange(faces.size):
                s = cond[ind]
                if s.lower() == "neu":
                    pass
                elif s.lower() == "dir":
                    self.is_dir[faces[ind]] = True
                    self.is_neu[faces[ind]] = False
                    self.is_rob[faces[ind]] = False
                elif s.lower() == "rob":
                    self.is_dir[faces[ind]] = False
                    self.is_neu[faces[ind]] = False
                    self.is_rob[faces[ind]] = True
                else:
                    raise ValueError("Boundary should be Dirichlet, Neumann or Robin")

    def __repr__(self) -> str:
        num_cond = self.is_neu.sum() + self.is_dir.sum() + self.is_rob.sum()
        s = (
            f"Boundary condition for scalar problem in {self.dim + 1} dimensions\n"
            f"Grid has {self.num_faces} faces.\n"
            f"Conditions set for {num_cond} faces, out of which "
            f"{self.is_internal.sum()} are internal boundaries.\n"
            f"Number of faces with Dirichlet conditions: {self.is_dir.sum()} \n"
            f"Number of faces with Neumann conditions: {self.is_neu.sum()} \n"
            f"Number of faces with Robin conditions: {self.is_rob.sum()} \n"
        )

        bc_sum = self.is_neu + self.is_dir + self.is_rob
        if np.any(bc_sum) > 1:
            s += "Conflicting boundary conditions set on {np.sum(bc_sum > 1)} faces.\n"

        not_bound = np.setdiff1d(np.arange(self.num_faces), self.bf)
        if np.any(self.is_dir[not_bound]):
            s += f"Dirichlet conditions set on {self.is_dir[not_bound].sum()}"
            s += " non-boundary faces.\n"
        if np.any(self.is_neu[not_bound]):
            s += f"Neumann conditions set on {self.is_neu[not_bound].sum()}"
            s += " non-boundary faces.\n"
        if np.any(self.is_rob[not_bound]):
            s += f"Robin conditions set on {self.is_rob[not_bound].sum()} "
            s += "non-boundary faces.\n"

        return s




