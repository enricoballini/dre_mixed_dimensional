from __future__ import annotations

from typing import Optional

import numpy as np

import porepy as pp










def points_are_planar(
    pts: np.ndarray, normal: Optional[np.ndarray] = None, tol: float = 1e-5
) -> bool:

    if normal is None:
        normal = pp.map_geometry.compute_normal(pts)
    else:
        normal = normal.flatten() / np.linalg.norm(normal)

    assert normal is not None
    normal = normal.reshape((-1, 1))
    cp = np.mean(pts, axis=1).reshape((-1, 1))
    dot_prod = np.linalg.norm(np.sum(normal * (pts - cp), axis=0))
    return bool(np.all(np.isclose(dot_prod, 0, atol=tol, rtol=0)))




def points_are_collinear(pts: np.ndarray, tol: float = 1e-5) -> bool:
    if pts.shape[1] == 1 or pts.shape[1] == 2:
        return True

    pt0 = pts[:, 0]
    pt1 = pts[:, 1]

    dist: float = 1.0
    for i in np.arange(pts.shape[1]):
        for j in np.arange(i + 1, pts.shape[1]):
            dist = max(dist, float(np.linalg.norm(pts[:, i] - pts[:, j])))

    coll = (
        np.array([np.linalg.norm(np.cross(p - pt0, pt1 - pt0)) for p in pts[:, 1:-1].T])
        / dist
    )
    return np.allclose(coll, np.zeros(coll.size), atol=tol, rtol=0)


