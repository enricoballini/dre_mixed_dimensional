import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

import data
import dre_model
from networks import l1_norm


def train(loss, params, optimizer, training_set, validation_set, batch_size, epochs, seed):
    @jax.jit
    def evaluate(params, batch):
        return loss(params, *batch)

    def update(params, state, batch):
        def total(params):
            terms = loss(params, *batch)
            return terms.sum(), terms

        gradients, terms = jax.grad(total, has_aux=True)(params)
        updates, state = optimizer.update(gradients, state, params)
        return optax.apply_updates(params, updates), state, terms

    update = jax.jit(update, donate_argnums=(0, 1))

    def mean_over_batches(indices, function):
        terms = []
        for start in range(0, len(indices), batch_size):
            chosen = indices[start : start + batch_size]
            terms.append(function(tuple(jax.device_put(x[chosen]) for x in current_set)))
        return np.asarray(jax.device_get(jnp.stack(terms))).mean(axis=0)

    def train_batch(batch):
        nonlocal params, state, number_of_updates
        params, state, terms = update(params, state, batch)
        number_of_updates += 1
        return terms

    rng = np.random.default_rng(seed)
    state = optimizer.init(params)
    number_of_updates = 0
    history = {"training": [], "validation": []}
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        indices = np.arange(len(training_set[0]))
        rng.shuffle(indices)
        current_set = training_set
        history["training"].append(mean_over_batches(indices, train_batch))
        if (epoch - 1) % 10 == 0:
            current_set = validation_set
            history["validation"].append(
                mean_over_batches(np.arange(len(validation_set[0])), lambda b: evaluate(params, b))
            )
            print(f"epoch {epoch}: validation loss {history['validation'][-1].sum():.3e}", flush=True)
    history = {key: np.array(value) for key, value in history.items()}
    history["number_of_updates"] = number_of_updates
    history["training_time_minutes"] = (time.time() - start_time) / 60
    return params, history


def trajectories(name):
    states, mu = data.load_runs(data.dataset_ids(name), data.training_times())
    states = states.astype(np.float32)
    return states[:, 0], states[:, 1:], mu.astype(np.float32)


def free_latent_loss(scaling, timestep):
    A, b, A_mu, b_mu = scaling

    def loss(params, u_0, u_new, mu):
        mu_scaled = mu * A_mu + b_mu
        u_new = u_new * A + b

        def step(z, _):
            z = z + timestep * dre_model.latent_dynamics(params, mu_scaled, z)
            return z, dre_model.decode(params, z, clip=False)

        z_0 = dre_model.encode(params, u_0 * A + b)
        _, prediction = jax.lax.scan(step, z_0, None, length=u_new.shape[1])
        error = jnp.mean((u_new - jnp.swapaxes(prediction, 0, 1)) ** 2)
        return jnp.asarray([error, 1e-9 * l1_norm(params)], dtype=jnp.float32)

    return loss
