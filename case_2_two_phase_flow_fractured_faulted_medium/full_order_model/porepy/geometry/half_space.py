import numpy as np


def point_inside_half_space_intersection(
    n: np.ndarray, x0: np.ndarray, pts: np.ndarray
) -> np.ndarray:
    if n.shape[0] != 3 or x0.shape[0] != 3 or pts.shape[0] != 3:
        raise ValueError("n, x0 and pts must be three dimensional")
    if n.shape[1] != x0.shape[1]:
        raise ValueError("There must be as many normal vectors as points")

    n_pts = pts.shape[1]
    in_hull = np.zeros(n_pts)
    x0 = np.repeat(x0[:, :, np.newaxis], n_pts, axis=2)
    n = np.repeat(n[:, :, np.newaxis], n_pts, axis=2)
    for i in range(x0.shape[1]):
        in_hull += np.sum((pts - x0[:, i, :]) * n[:, i, :], axis=0) <= 0

    return in_hull == x0.shape[1]


def half_space_interior_point(
    n: np.ndarray, x0: np.ndarray, pts: np.ndarray, recompute: bool = True
) -> np.ndarray:
    import scipy.optimize as opt

    dim = (1, n.shape[1])
    c = np.array([0, 0, 0, 0, -1])
    A_ub: np.ndarray = np.vstack((n, [np.sum(-n * x0, axis=0)], np.ones(dim))).T
    b_ub = np.zeros(dim).T
    b_min, b_max = np.amin(pts, axis=1), np.amax(pts, axis=1)
    bounds = (
        (b_min[0], b_max[0]),
        (b_min[1], b_max[1]),
        (b_min[2], b_max[2]),
        (0, None),
        (0, None),
    )
    res = opt.linprog(c, A_ub, b_ub, bounds=bounds)

    if recompute and (not res.success or np.all(np.isclose(res.x[3:], 0))):
        return half_space_interior_point(-n, x0, pts, False)

    if res.success and not np.all(np.isclose(res.x[3:], 0)):
        return np.array(res.x[:3]) / res.x[3]
    else:
        raise ValueError("Half space intersection empty")


