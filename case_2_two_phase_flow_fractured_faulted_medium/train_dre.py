import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax

import data
import dre_model
from networks import l1_norm, number_of_weights
from training import train

EPOCHS, BATCH_SIZE = 501, 16
seed = int(sys.argv[1])
folder = data.DATA.parent / "results" / f"dre_seed{seed}"

scaling = data.scaling()
A, b, A_mu, b_mu = (jnp.asarray(x) for x in scaling)
timestep = data.timestep()


def pairs_of_snapshots(name):
    states, mu = data.load_runs(data.dataset_ids(name), data.training_times())
    states = states.astype(np.float32)
    old = states[:, :-1].reshape(-1, states.shape[-1])
    new = states[:, 1:].reshape(-1, states.shape[-1])
    return old, new, np.repeat(mu.astype(np.float32), states.shape[1] - 1, axis=0)


def loss(params, u_old, u_new, mu):
    u_old, u_new = u_old * A + b, u_new * A + b
    z_old = dre_model.encode(params, u_old)
    z_new = dre_model.encode(params, u_new)
    reconstruction = jnp.mean((dre_model.decode(params, z_old, clip=False) - u_old) ** 2) + jnp.mean(
        (dre_model.decode(params, z_new, clip=False) - u_new) ** 2
    )
    z_old, z_new = jax.lax.stop_gradient(z_old), jax.lax.stop_gradient(z_new)
    dynamics = dre_model.latent_dynamics(params, mu * A_mu + b_mu, z_old)
    residual = jnp.mean(((z_new - z_old) - timestep * dynamics) ** 2)
    return jnp.asarray([reconstruction, residual, 1e-9 * l1_norm(params)], dtype=jnp.float32)


training_set, validation_set = pairs_of_snapshots("training"), pairs_of_snapshots("validation")
params = dre_model.initial_params(seed)
for name, network in params.items():
    print(f"weights of the {name}: {number_of_weights(network)}")
number_of_batches = int(np.ceil(len(training_set[0]) / BATCH_SIZE))
optimizer = optax.adam(optax.piecewise_constant_schedule(1e-3, {100 * number_of_batches: 0.1}))

params, history = train(loss, params, optimizer, training_set, validation_set, BATCH_SIZE, EPOCHS, seed)
dre_model.save(folder, params, scaling)
np.savez(folder / "history.npz", **history)
