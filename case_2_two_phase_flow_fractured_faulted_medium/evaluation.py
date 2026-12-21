import numpy as np

import data

T_TRAIN_END, T_TEST_END = 1.34, 1.6


def variables():
    folder = data.DATA / "0"
    dofs = np.load(folder / "dofs_primary_vars.npy", allow_pickle=True)
    dofs = list(dofs) if dofs.dtype == object else list(np.atleast_2d(dofs))
    saturation = np.sort(np.load(folder / "dofs_constraint.npy").astype(int))
    volumes = [np.load(folder / "volumes_subdomains.npy"), np.load(folder / "volumes_interfaces.npy")]
    out = {}
    for var_dofs, domain in zip(dofs, np.load(folder / "vars_domain.npy")):
        var_dofs = np.asarray(var_dofs, dtype=int)
        name = "S" if np.array_equal(np.sort(var_dofs), saturation) else "p"
        out[name] = (var_dofs, volumes[int(domain)])
    return out


def relative_errors(u_rom, u_fom, variable):
    dofs, volumes = variable
    difference = u_rom[..., dofs] - u_fom[..., dofs]
    error = np.sqrt((difference**2 @ volumes) / (u_fom[..., dofs] ** 2 @ volumes))
    return np.where(np.isfinite(error), error, np.inf)


def test_errors(u_rom, u_fom):
    return {name: relative_errors(u_rom, u_fom, variable) for name, variable in variables().items()}


def time_windows(err, times, number_of_edges=50):
    step = (times[-1] - times[0]) / number_of_edges
    edges = np.linspace(times[0] - step, times[-1] + step, number_of_edges)
    middle = (times[:-1] + times[1:]) / 2
    old_edges = np.concatenate(
        ([times[0] - (middle[0] - times[0])], middle, [times[-1] + (times[-1] - middle[-1])])
    )
    overlap = np.minimum(edges[1:, None], old_edges[None, 1:]) - np.maximum(edges[:-1, None], old_edges[None, :-1])
    projection = np.clip(overlap, 0, None) / (edges[1:] - edges[:-1])[:, None]
    err = np.nan_to_num(err, nan=1e30, posinf=1e30)  # avoids 0 * inf
    return err @ projection.T, (edges[:-1] + edges[1:]) / 2


def paper_windows(err, times):
    err, centers = time_windows(err, times)
    end = np.flatnonzero(np.isclose(centers, T_TEST_END, atol=0.02, rtol=0))[0]
    return err[:, :end], centers[:end]


def statistics(err, times):
    err, centers = paper_windows(err, times)
    mean, p95 = err.mean(axis=0), np.percentile(err, 95, axis=0)
    train, extrapolation = (centers >= 0) & (centers <= T_TRAIN_END), centers > T_TRAIN_END
    return {
        "train_mean": 100 * float(mean[train].mean()),
        "train_p95_max": 100 * float(p95[train].max()),
        "extrap_mean_max": 100 * float(mean[extrapolation].max()),
        "extrap_p95_max": 100 * float(p95[extrapolation].max()),
    }
