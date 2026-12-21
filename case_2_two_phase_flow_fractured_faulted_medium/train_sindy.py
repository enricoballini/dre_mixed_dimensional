import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import data
import dre_model
import evaluation

sys.path.append(str(data.DATA.parents[1]))
from src.sindy import LeastSquares, Library

jax.config.update("jax_default_matmul_precision", "highest")

DEGREES = (1, 2, 3, 4, 5, 6)
THRESHOLDS = (0.0, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1)
RIDGES = (1e-10, 1e-8, 1e-6, 1e-4)

seed = int(sys.argv[1])
folder = data.DATA.parent / "results" / f"sindy_seed{seed}"
folder.mkdir(parents=True, exist_ok=True)

params, scaling = dre_model.load(data.DATA.parent / "results" / f"dre_seed{seed}")
A, b, A_mu, b_mu = (np.asarray(x) for x in scaling)
timestep = data.timestep()


def load(name, times):
    states, mu = data.load_runs(data.dataset_ids(name), times)
    return states.astype(np.float32), mu.astype(np.float32)


def make_rollout(library, number_of_steps):
    @jax.jit
    def rollout(coef, u_0, mu):
        mu_scaled = mu * A_mu + b_mu

        def step(z, _):
            z = z + timestep * library(jnp.concatenate((mu_scaled, z), axis=-1), xp=jnp) @ coef
            return z, z

        z_0 = dre_model.encode(params, u_0 * A + b)
        _, z = jax.lax.scan(step, z_0, None, length=number_of_steps)
        z = jnp.concatenate((z_0[None], z), axis=0)
        return (dre_model.decode(params, z, clip=True) - b) / A

    return rollout


training_times, test_times = data.training_times(), data.test_times()
states, mu = load("training", training_times)
z = np.asarray(dre_model.encode(params, states * A + b))
mu_scaled = mu * A_mu + b_mu
x = np.concatenate(
    (np.broadcast_to(mu_scaled[:, None], z[:, :-1].shape[:2] + mu.shape[1:]), z[:, :-1]), axis=-1
).reshape(-1, mu.shape[1] + z.shape[-1])
y = ((z[:, 1:] - z[:, :-1]) / timestep).reshape(-1, z.shape[-1])
validation, mu_validation = load("validation", training_times)
saturation = evaluation.variables()["S"]

search = []
start = time.perf_counter()
for degree in DEGREES:
    library = Library(x, degree)
    least_squares = LeastSquares(library(x), y)
    rollout = make_rollout(library, len(training_times) - 1)
    for threshold in THRESHOLDS:
        for ridge in RIDGES:
            coef = least_squares.stlsq(threshold, ridge).astype(np.float32)
            u = np.swapaxes(np.asarray(rollout(coef, validation[:, 0], mu_validation)), 0, 1)
            error = evaluation.relative_errors(u, validation, saturation)[:, 1:].mean()
            search.append({"degree": degree, "threshold": threshold, "ridge": ridge, "error": float(error)})
            print(search[-1], flush=True)
search_time = time.perf_counter() - start
best = min(search, key=lambda s: s["error"])

start = time.perf_counter()
library = Library(x, best["degree"])
coef = LeastSquares(library(x), y).stlsq(best["threshold"], best["ridge"])
fit_time = time.perf_counter() - start
coef = coef.astype(np.float32)

test, mu_test = load("test", test_times)
u = np.swapaxes(np.asarray(make_rollout(library, len(test_times) - 1)(coef, test[:, 0], mu_test)), 0, 1)
np.savez(folder / "errors.npz", times=test_times, **evaluation.test_errors(u, test))
summary = {
    "selected": best,
    "nonzero_coefficients": int((coef != 0).sum()),
    "coefficients": int(coef.size),
    "training_samples": int(x.shape[0]),
    "selection_time_s": search_time,
    "fit_time_s": fit_time,
}
with open(folder / "summary.json", "w") as file:
    json.dump(summary, file, indent=1)
