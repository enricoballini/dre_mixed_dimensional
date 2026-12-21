from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def dataset_ids(name):
    return np.loadtxt(DATA / f"{name}_dataset_id").astype(int)


def training_times():
    return np.loadtxt(DATA / str(dataset_ids("training")[0]) / "PRUNED_TRAINING_TIMES")


def test_times():
    return np.loadtxt(DATA / "TEST_TIMES")


def timestep():
    return float(np.loadtxt(DATA / "TIMESTEP_NN"))


def load_runs(run_ids, times):
    states = np.stack(
        [np.stack([np.load(DATA / str(i) / f"solution_{t:.10f}.npy") for t in times]) for i in run_ids]
    )
    mu = np.stack([np.loadtxt(DATA / f"mu_param_{i}") for i in run_ids])
    return states, mu


def scaling():
    states, _ = load_runs(dataset_ids("training"), training_times())
    low, high = states.min(axis=(0, 1)), states.max(axis=(0, 1))
    span = np.maximum(high - low, 1e-12)
    A, b = 1 / span, -(low / span)
    constant = A > 1e7
    A[constant], b[constant] = 1, 0
    mu_low, mu_high = np.loadtxt(DATA / "parameters_range")
    mu_span = np.maximum(mu_high - mu_low, 1e-12)
    return tuple(x.astype(np.float32) for x in (A, b, 1 / mu_span, -(mu_low / mu_span)))
