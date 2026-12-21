import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

import data
import dre_model
import evaluation
import training
from networks import apply_linear, apply_mlp, init_mlp, l1_norm

LATENT_SIZE = dre_model.LATENT_SIZE_SF + dre_model.LATENT_SIZE_OXYGEN

seed = int(sys.argv[1])
folder = data.RESULTS / f"single_latent_state_seed{seed}"
folder.mkdir(parents=True, exist_ok=True)


def encode(params, x):
    return apply_linear(params["encoder"], x)


def decode(params, z):
    return dre_model.apply_decoder(params["decoder"], z)


def latent_dynamics(params, mu, z):
    return apply_mlp(params["latent_dynamics"], jnp.concatenate((mu, z), axis=-1))


start_time = time.time()
rng = np.random.default_rng(seed)
(snapshots, mu), (validation, _), scaling = data.training_data()
A, b, A_mu, b_mu = scaling
validation = jnp.asarray(validation)
lq = data.lq_coefficients()
n_nodes = snapshots.shape[-1] // 2
A_sf = jnp.asarray(A[:n_nodes])
A_oxygen, b_oxygen = jnp.asarray(A[n_nodes:]), jnp.asarray(b[n_nodes:])

encoder, decoder = dre_model.pca_autoencoder(snapshots, LATENT_SIZE, jax.random.PRNGKey(seed + 2))
sizes = [mu.shape[1] + LATENT_SIZE] + [dre_model.SIZE_HIDDEN_DYNAMICS] * 5 + [LATENT_SIZE]
params = {
    "encoder": encoder,
    "decoder": decoder,
    "latent_dynamics": init_mlp(sizes, jax.random.PRNGKey(seed + 1), final_activation=True),
}


def known(params, z):
    oxygen = (decode(params, z)[..., n_nodes:] - b_oxygen) / A_oxygen
    return (A_sf * dre_model.lq_decrement(oxygen, lq)) @ params["encoder"]["w"][:n_nodes]


snapshots = jnp.asarray(snapshots)
mu = jnp.asarray(mu)
n_runs, n_times = snapshots.shape[:2]
pairs = np.stack(np.meshgrid(np.arange(n_runs), np.arange(n_times - 1), indexing="ij"), -1).reshape(-1, 2)
n_batches = int(np.ceil(pairs.shape[0] / training.BATCH_SIZE))
schedule = optax.piecewise_constant_schedule(
    training.LEARNING_RATE,
    {int(fraction * training.EPOCHS) * n_batches: 0.1 for fraction in (0.2, 0.6, 0.8)},
)
labels = {name: jax.tree_util.tree_map(lambda _: name, value) for name, value in params.items()}
optimizer = optax.multi_transform(
    {
        "latent_dynamics": optax.adam(schedule),
        "encoder": optax.set_to_zero(),
        "decoder": optax.adam(lambda c: training.DECODER_LEARNING_RATE_FACTOR * schedule(c)),
    },
    labels,
)
opt_state = optimizer.init(params)


def loss(params, snapshots, pairs, use_dynamics):
    u_old = snapshots[pairs[:, 0], pairs[:, 1]]
    u_new = snapshots[pairs[:, 0], pairs[:, 1] + 1]
    z_old, z_new = encode(params, u_old), encode(params, u_new)
    reconstruction = jnp.mean((decode(params, z_old) - u_old) ** 2) + jnp.mean((decode(params, z_new) - u_new) ** 2)
    z_old, z_new = jax.lax.stop_gradient(z_old), jax.lax.stop_gradient(z_new)
    increment = jax.lax.stop_gradient(known(params, z_old))
    residual = z_new - z_old - data.TIMESTEP * (increment + latent_dynamics(params, mu[pairs[:, 0]], z_old))
    regularization = 1e-9 * l1_norm(params["latent_dynamics"])
    return reconstruction + use_dynamics * jnp.mean(residual**2) + regularization


@jax.jit
def train_step(params, opt_state, snapshots, pairs, use_dynamics):  # snapshots as argument: low memory
    grads = jax.grad(loss)(params, snapshots, pairs, use_dynamics)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state


@jax.jit
def reconstruction_error(params):
    return jnp.mean((decode(params, encode(params, validation)) - validation) ** 2)


best_decoder = (float(reconstruction_error(params)), params["decoder"], 0)
for epoch in range(1, training.EPOCHS + 1):
    use_dynamics = jnp.asarray(1.0 if epoch > 1 else 0.0)
    order = rng.permutation(pairs.shape[0])
    for s in range(0, order.shape[0], training.BATCH_SIZE):
        batch = jnp.asarray(pairs[order[s : s + training.BATCH_SIZE]])
        params, opt_state = train_step(params, opt_state, snapshots, batch, use_dynamics)
    if (epoch - 1) % training.VALIDATE_EVERY == 0:
        error = float(reconstruction_error(params))
        if error < best_decoder[0]:
            best_decoder = (error, params["decoder"], epoch)
        if (epoch - 1) % 100 == 0:
            print(f"epoch {epoch}, {time.time() - start_time:.0f} s", flush=True)
params["decoder"] = best_decoder[1]
dre_model.save(folder, params, scaling)


def rollout(params, u_0, mu):
    z_0 = encode(params, u_0)

    def body(z, _):
        z = z + data.TIMESTEP * (known(params, z) + latent_dynamics(params, mu, z))
        return z, decode(params, z)

    _, u = jax.lax.scan(body, z_0, None, length=n_times - 1)
    return jnp.concatenate((decode(params, z_0)[None], u), axis=0)


rollout_batch = jax.jit(jax.vmap(rollout, in_axes=(None, 0, 0), out_axes=1))


def solve_batch(u_0, mu):
    return jnp.moveaxis(rollout_batch(params, jnp.asarray(u_0), jnp.asarray(mu)), 0, 1)


with jax.default_matmul_precision("highest"):
    np.savez(folder / "errors.npz", **evaluation.rom_errors(solve_batch, scaling))
with open(folder / "summary.json", "w") as file:
    json.dump({"decoder_epoch": best_decoder[2], "training_time_s": time.time() - start_time}, file, indent=1)
