from __future__ import annotations

from typing import Any, Optional

import numpy as np

import porepy as pp





def map_grid(
    g: pp.Grid,
    tol: float = 1e-5,
    R: Optional[np.ndarray[Any, np.dtype[np.float64]]] = None,
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.int64]],
    np.ndarray[Any, np.dtype[np.float64]],
]:
    cell_centers = g.cell_centers
    face_normals = g.face_normals
    face_centers = g.face_centers
    nodes = g.nodes

    if g.dim == 0 or g.dim == 3:
        if R is None:
            R = np.eye(3)

        return (
            cell_centers,
            face_normals,
            face_centers,
            R,
            np.ones(3, dtype=bool),
            nodes,
        )

    else:
        if R is None:
            if g.dim == 2:
                R = project_plane_matrix(g.nodes, tol=tol)
            else:
                R = project_line_matrix(g.nodes)

        face_centers = np.dot(R, face_centers)

        check = np.sum(np.abs(face_centers.T - face_centers[:, 0]), axis=0)
        check /= np.sum(check)
        dim = np.logical_not(np.isclose(check, 0, atol=tol, rtol=0))
        assert g.dim == np.sum(dim)
        face_centers = face_centers[dim, :]
        cell_centers = np.dot(R, cell_centers)[dim, :]
        face_normals = np.dot(R, face_normals)[dim, :]
        nodes = np.dot(R, nodes)[dim, :]

    return cell_centers, face_normals, face_centers, R, dim, nodes


def sort_points_on_line(
    pts: np.ndarray[Any, np.dtype[np.float64]], tol: float = 1e-5
) -> np.ndarray[Any, np.dtype[np.float64]]:
    if pts.shape[1] == 1:
        return np.array([0])
    assert pp.geometry_property_checks.points_are_collinear(pts, tol)

    nd, _ = pts.shape

    rot = project_line_matrix(pts)
    p = rot.dot(pts)

    mean = np.mean(p, axis=1)
    p -= mean.reshape((nd, 1))

    dx = p.max(axis=1) - p.min(axis=1)
    active_dim = np.where(dx > tol)[0]
    assert active_dim.size == 1, "Points should be co-linear"
    return np.argsort(p[active_dim])[0]


def project_points_to_line(
    p: np.ndarray[Any, np.dtype[np.float64]], tol: float = 1e-4
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    int,
    np.ndarray[Any, np.dtype[np.int64]],
]:
    center = np.mean(p, axis=1).reshape((-1, 1))
    p = p - center

    if p.shape[0] == 2:
        p = np.vstack((p, np.zeros(p.shape[1])))

    if not pp.geometry_property_checks.points_are_collinear(p, tol):
        raise ValueError("Elements are not colinear")
    tangent = compute_tangent(p)
    rot = project_line_matrix(p, tangent)

    p_1d = rot.dot(p)
    sum_coord = np.sum(np.abs(p_1d), axis=1)
    sum_coord /= np.amax(sum_coord)
    active_dimension = np.logical_not(np.isclose(sum_coord, 0, atol=tol, rtol=0))

    assert np.sum(active_dimension) == 1
    coord_1d = p_1d[active_dimension]
    sort_ind = np.argsort(coord_1d)[0]
    sorted_coord = coord_1d[0, sort_ind]

    return sorted_coord, rot, active_dimension, sort_ind


def project_plane_matrix(
    pts: np.ndarray[Any, np.dtype[np.float64]],
    normal: Optional[np.ndarray[Any, np.dtype[np.float64]]] = None,
    tol: float = 1e-5,
    reference: Optional[np.ndarray[Any, np.dtype[np.float64]]] = None,
    check_planar: bool = True,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    if reference is None:
        reference = np.array([0, 0, 1])

    if normal is None:
        normal = compute_normal(pts, tol=tol)
    else:
        normal = np.asarray(normal)
        normal = normal.flatten() / np.linalg.norm(normal)
    assert normal is not None

    if check_planar:
        assert pp.geometry_property_checks.points_are_planar(pts, normal, tol)

    reference = np.asarray(reference, dtype=float)
    angle = np.arccos(np.dot(normal, reference))
    vect = np.array(
        [
            normal[1] * reference[2] - normal[2] * reference[1],
            normal[2] * reference[0] - normal[0] * reference[2],
            normal[0] * reference[1] - normal[1] * reference[0],
        ]
    )
    return rotation_matrix(angle, vect)


def project_line_matrix(
    pts: np.ndarray[Any, np.dtype[np.float64]],
    tangent: Optional[np.ndarray[Any, np.dtype[np.float64]]] = None,
    reference: Optional[np.ndarray[Any, np.dtype[np.float64]]] = None,
) -> np.ndarray[Any, np.dtype[np.float64]]:

    if tangent is None:
        tangent = compute_tangent(pts)
    else:
        tangent = tangent.flatten() / np.linalg.norm(tangent)

    if reference is None:
        reference = np.array([0.0, 0.0, 1.0])

    assert type(tangent) == np.ndarray

    reference = np.asarray(reference, dtype=float)
    angle = np.arccos(np.dot(tangent, reference))
    vect = np.array(
        [
            tangent[1] * reference[2] - tangent[2] * reference[1],
            tangent[2] * reference[0] - tangent[0] * reference[2],
            tangent[0] * reference[1] - tangent[1] * reference[0],
        ]
    )
    return rotation_matrix(angle, vect)


def rotation_matrix(
    a: float, vect: np.ndarray[Any, np.dtype[np.float64]]
) -> np.ndarray[Any, np.dtype[np.float64]]:
    if np.allclose(vect, np.zeros(3)):
        return np.identity(3)
    vect = vect / np.linalg.norm(vect)

    W = np.array(
        [[0.0, -vect[2], vect[1]], [vect[2], 0.0, -vect[0]], [-vect[1], vect[0], 0.0]]
    )
    return (
        np.identity(3)
        + np.sin(a) * W
        + (1.0 - np.cos(a)) * np.linalg.matrix_power(W, 2)
    )






def compute_normal(
    pts: np.ndarray[Any, np.dtype[np.float64]], tol: float = 1e-5
) -> np.ndarray:
    if pts.shape[1] <= 2:
        raise ValueError("in compute_normal: pts.shape[1] must be larger than 2")

    center = pts.mean(axis=1).reshape((-1, 1))
    v = pts - center


    nrm = np.linalg.norm(v, axis=0)
    v1_ind = np.argmax(nrm)
    v1 = v[:, v1_ind]

    cross = np.array(
        [
            v1[1] * v[2] - v1[2] * v[1],
            v1[2] * v[0] - v1[0] * v[2],
            v1[0] * v[1] - v1[1] * v[0],
        ]
    )

    cross_ind = np.argmax(np.linalg.norm(cross, axis=0))

    normal = cross[:, cross_ind]

    nrm_scaling = nrm[v1_ind] * nrm[cross_ind]

    if np.allclose(normal, np.zeros(3), atol=tol * nrm_scaling):
        raise RuntimeError(
            "Unable to calculate normal from point set. Are all points collinear?"
        )
    return normal / np.linalg.norm(normal)




def compute_tangent(
    pts: np.ndarray[Any, np.dtype[np.float64]], check: bool = True
) -> np.ndarray[Any, np.dtype[np.float64]]:

    mean_pts = np.mean(pts, axis=1).reshape((-1, 1))
    tangent = pts - mean_pts
    max_ind = np.argmax(np.sum(tangent**2, axis=0))
    tangent = tangent[:, max_ind]
    if check:
        assert not np.allclose(tangent, np.zeros(3))
    return tangent / np.linalg.norm(tangent)
