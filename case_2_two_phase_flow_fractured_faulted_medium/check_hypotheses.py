import numpy as np

import data

times = data.training_times()
run_ids = np.concatenate((data.dataset_ids("training"), data.dataset_ids("validation")))
states, mu = data.load_runs(run_ids, times)
n_runs, n_times, n_dofs = states.shape
points = states.reshape(-1, n_dofs)
square_norms = np.sum(points**2, axis=1)


def square_distances(rows):
    return np.maximum(square_norms[rows, None] + square_norms[None, :] - 2 * points[rows] @ points.T, 0) / n_dofs


ratios = []
for run in range(n_runs):
    rows = np.arange(run * n_times, (run + 1) * n_times)
    distances = np.sqrt(square_distances(rows)[:, rows])
    median_step = np.median(np.diag(distances, k=1))
    np.fill_diagonal(distances, np.inf)
    ratios.append(distances.min() / median_step)
print(f"injectivity in t: {min(ratios):.4f}")

run_of_point = np.repeat(np.arange(n_runs), n_times)
coordinates = np.column_stack((np.tile(times, n_runs), mu[run_of_point]))
nearest = np.zeros(len(points), dtype=int)
for start in range(0, len(points), 512):
    rows = np.arange(start, min(start + 512, len(points)))
    distances = square_distances(rows)
    distances[run_of_point[rows, None] == run_of_point[None, :]] = np.inf
    nearest[rows] = np.argmin(distances, axis=1)
skill = 1 - np.mean((coordinates - coordinates[nearest]) ** 2, axis=0) / (2 * np.var(coordinates, axis=0))
for name, value in zip(("t", "log K_45", "h"), skill):
    print(f"skill in recovering {name}: {value:.2f}")
