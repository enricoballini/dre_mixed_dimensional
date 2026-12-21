import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import data
import dre_model
import evaluation

sys.path.append(str(data.CASE.parent))
from src.sindy import LeastSquares, Library

jax.config.update("jax_default_matmul_precision", "highest")

DEGREES = (1, 2)
THRESHOLDS = (0.0, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1)
RIDGES = (1e-8, 1e-6, 1e-4, 1e-2)

seed = int(sys.argv[1])
folder = data.RESULTS / f"sindy_seed{seed}"
folder.mkdir(parents=True, exist_ok=True)

params, scaling = dre_model.load(data.RESULTS / f"dre_seed{seed}")
A, b, A_mu, b_mu = (np.asarray(x) for x in scaling)
lq = data.lq_coefficients()
timestep = data.TIMESTEP
volumes = data.volumes()
n_sf = dre_model.LATENT_SIZE_SF
number_of_steps = data.NUMBER_OF_FRACTIONS


def load(name):
    states, mu = data.load_runs(name)
    return states.astype(np.float32), mu.astype(np.float32)


def make_rollout(library):
    @jax.jit
    def rollout(coef, u_0, mu):
        A, b, A_mu, b_mu = scaling
        mu_scaled = mu * A_mu + b_mu
        z_0 = dre_model.encode(params, u_0 * A + b)

        def body(z, _):
            z_sf = z[..., :n_sf] + timestep * dre_model.known_increment(params, z, scaling, lq)
            theta = library(jnp.concatenate((mu_scaled, z), axis=-1), xp=jnp)
            z_oxygen = z[..., n_sf:] + timestep * theta @ coef
            z = jnp.concatenate((z_sf, z_oxygen), axis=-1)
            return z, z

        _, z_steps = jax.lax.scan(body, z_0, None, length=number_of_steps)
        z_all = jnp.concatenate((z_0[None], z_steps), axis=0)
        return (dre_model.decode(params, z_all) - b) / A

    return rollout


runs, mu = load("training")
nodes = data.points()
n_nodes = nodes.shape[0]
p_max = float(runs[..., n_nodes:].max())  # larger pO2: diverged
z, mu_all = [], []
for axes in ((),) + data.REFLECTIONS:
    permutation = data.reflection_permutation(nodes, axes) if axes else np.arange(n_nodes)
    dofs = np.concatenate((permutation, permutation + n_nodes))
    z.append(np.asarray(dre_model.encode(params, runs[..., dofs] * A + b)))
    mu_all.append(mu)
del runs
z, mu_all = np.concatenate(z), np.concatenate(mu_all)
mu_scaled = mu_all * A_mu + b_mu
x = np.concatenate(
    (np.broadcast_to(mu_scaled[:, None], z[:, :-1].shape[:2] + mu.shape[1:]), z[:, :-1]), axis=-1
).reshape(-1, mu.shape[1] + z.shape[-1])
y = ((z[:, 1:, n_sf:] - z[:, :-1, n_sf:]) / timestep).reshape(-1, z.shape[-1] - n_sf)

validation, mu_validation = load("validation")
search = []
start = time.perf_counter()
for degree in DEGREES:
    library = Library(x, degree)
    least_squares = LeastSquares(library(x), y)
    rollout = make_rollout(library)
    for threshold in THRESHOLDS:
        for ridge in RIDGES:
            coef = least_squares.stlsq(threshold, ridge).astype(np.float32)
            u = np.swapaxes(np.asarray(rollout(coef, validation[:, 0], mu_validation)), 0, 1)
            error = evaluation.errors(u, validation, volumes)
            diverged = ~np.isfinite(error["oxygen"]) | (error["oxygen"] > p_max)
            search.append(
                {
                    "degree": degree,
                    "threshold": threshold,
                    "ridge": ridge,
                    "validation_log10": float(error["log10"][:, 1:].mean()),
                    "validation_diverged_runs": int(diverged.any(axis=1).sum()),
                }
            )
            print(search[-1], flush=True)
    del least_squares
search_time = time.perf_counter() - start
best = min((s for s in search if s["validation_diverged_runs"] == 0), key=lambda s: s["validation_log10"])
del validation

start = time.perf_counter()
library = Library(x, best["degree"])
coef = LeastSquares(library(x), y).stlsq(best["threshold"], best["ridge"])
fit_time = time.perf_counter() - start
coef = coef.astype(np.float32)

test, mu_test = load("test")
u = np.swapaxes(np.asarray(make_rollout(library)(coef, test[:, 0], mu_test)), 0, 1)
np.savez(folder / "errors.npz", **{f"test_{k}": v for k, v in evaluation.errors(u, test, volumes).items()})
smallest = min(search, key=lambda s: s["validation_log10"])
summary = {
    "selected": best,
    "nonzero_coefficients": int((coef != 0).sum()),
    "coefficients": int(coef.size),
    "training_samples": int(x.shape[0]),
    "selection_time_s": search_time,
    "fit_time_s": fit_time,
    "p_max_mmHg": p_max,
    "candidates": len(search),
    "diverging_candidates": sum(s["validation_diverged_runs"] > 0 for s in search),
    "diverged_validation_runs_of_smallest_error": smallest["validation_diverged_runs"],
    "validation_runs": len(mu_validation),
}
with open(folder / "summary.json", "w") as file:
    json.dump(summary, file, indent=1)
