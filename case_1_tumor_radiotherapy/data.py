import csv
import json
from pathlib import Path

import numpy as np

CASE = Path(__file__).resolve().parent
DATA = CASE / "data"
SNAPSHOTS = DATA / "snapshots"
RESULTS = CASE / "results"

NUMBER_OF_FRACTIONS = 15
TIMESTEP = 1.0
BASELINE_GRAPHS = {"training": range(1, 71), "validation": range(71, 86), "test": range(86, 101)}
REFLECTIONS = ((0,), (1,), (0, 1))


def manifest():
    with open(SNAPSHOTS / "manifest_rows.csv") as file:
        return list(csv.DictReader(file))


def dataset_ids(name):
    graph = np.array([int(row["baseline_network_id"]) for row in manifest()])
    return np.where(np.isin(graph, BASELINE_GRAPHS[name]))[0]


def load_runs(name):
    ids = dataset_ids(name)
    states = np.load(DATA / "states.npy", mmap_mode="r")
    return np.asarray(states[ids]), np.load(DATA / "parameters.npy")[ids]


def points():
    return np.load(SNAPSHOTS / "inputs" / "vtk_points.npy").astype(np.float64)


def volumes():
    return np.load(DATA / "volumes.npy")


def lq_coefficients():
    with open(DATA / "lq_coefficients.json") as file:
        return json.load(file)


def reflection_permutation(nodes, axes):
    low, high = nodes.min(axis=0), nodes.max(axis=0)
    reflected = nodes.copy()
    for axis in axes:
        reflected[:, axis] = low[axis] + high[axis] - reflected[:, axis]
    index = {tuple(np.round(p, 5)): j for j, p in enumerate(nodes)}
    return np.array([index[tuple(np.round(p, 5))] for p in reflected])


def augment(states, mu):
    nodes = points()
    n_runs, n_nodes = states.shape[0], nodes.shape[0]
    augmented = np.empty(((1 + len(REFLECTIONS)) * n_runs,) + states.shape[1:], dtype=states.dtype)
    augmented[:n_runs] = states
    for j, axes in enumerate(REFLECTIONS):
        permutation = reflection_permutation(nodes, axes)
        dofs = np.concatenate((permutation, permutation + n_nodes))
        augmented[(j + 1) * n_runs : (j + 2) * n_runs] = states[..., dofs]
    return augmented, np.concatenate([mu] * (1 + len(REFLECTIONS)))


def scaling_of(states, mu):
    flat = states.reshape(-1, states.shape[-1])
    low, high = flat.min(axis=0), flat.max(axis=0)
    A = 1 / np.maximum(high - low, 1e-12)
    b = -low * A
    constant = A > 1e7
    A[constant], b[constant] = 1, 0
    A_mu = 1 / np.maximum(mu.max(axis=0) - mu.min(axis=0), 1e-12)
    b_mu = -mu.min(axis=0) * A_mu
    return tuple(x.astype(np.float32) for x in (A, b, A_mu, b_mu))


def training_data():
    states, mu = load_runs("training")
    states, mu = augment(states.astype(np.float32), mu.astype(np.float32))
    A, b, A_mu, b_mu = scaling = scaling_of(states, mu)
    states *= A
    states += b
    validation, mu_validation = load_runs("validation")
    validation = validation.astype(np.float32) * A + b
    mu_validation = mu_validation.astype(np.float32) * A_mu + b_mu
    return (states, mu * A_mu + b_mu), (validation, mu_validation), scaling
