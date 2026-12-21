import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

import data
import dre_model
from networks import apply_mlp, l1_norm

EPOCHS = 1001
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
DECODER_LEARNING_RATE_FACTOR = 0.01
VALIDATE_EVERY = 10


def train(
    params,
    training_set,
    validation_set,
    scaling,
    seed,
    epochs=EPOCHS,
    decoder_learning_rate_factor=DECODER_LEARNING_RATE_FACTOR,
    volumes=None,
):
    start_time = time.time()
    snapshots, mu = (jnp.asarray(x) for x in training_set)
    validation_snapshots, validation_mu = (jnp.asarray(x) for x in validation_set)
    scaling = tuple(jnp.asarray(x) for x in scaling)
    rng = np.random.default_rng(seed)

    def pairs_of(states):
        n_runs, n_times = states.shape[:2]
        grid = np.meshgrid(np.arange(n_runs), np.arange(n_times - 1), indexing="ij")
        return np.stack(grid, -1).reshape(-1, 2)

    pairs, validation_pairs = pairs_of(snapshots), pairs_of(validation_snapshots)
    n_batches = int(np.ceil(pairs.shape[0] / BATCH_SIZE))
    schedule = optax.piecewise_constant_schedule(
        init_value=LEARNING_RATE,
        boundaries_and_scales={int(fraction * epochs) * n_batches: 0.1 for fraction in (0.2, 0.6, 0.8)},
    )
    group_of = {
        "encoder_sf": "encoder",
        "encoder_oxygen": "encoder",
        "decoder_sf": "decoder",
        "decoder_oxygen": "decoder",
        "latent_dynamics": "latent_dynamics",
    }
    optimizer = optax.multi_transform(
        {
            "latent_dynamics": optax.adam(schedule),
            "encoder": optax.set_to_zero(),
            "decoder": optax.set_to_zero()
            if decoder_learning_rate_factor == 0
            else optax.adam(lambda c: decoder_learning_rate_factor * schedule(c)),
        },
        {name: jax.tree_util.tree_map(lambda _: group_of[name], value) for name, value in params.items()},
    )
    opt_state = optimizer.init(params)

    def loss(params, snapshots, mu, pairs, use_dynamics):
        u_old = snapshots[pairs[:, 0], pairs[:, 1]]
        u_new = snapshots[pairs[:, 0], pairs[:, 1] + 1]
        z_old = dre_model.encode(params, u_old)
        z_new = dre_model.encode(params, u_new)
        reconstruction = jnp.mean((dre_model.decode(params, z_old) - u_old) ** 2) + jnp.mean(
            (dre_model.decode(params, z_new) - u_new) ** 2
        )
        z_old, z_new = jax.lax.stop_gradient(z_old), jax.lax.stop_gradient(z_new)
        n_sf = dre_model.LATENT_SIZE_SF
        dynamics = apply_mlp(params["latent_dynamics"], jnp.concatenate((mu[pairs[:, 0]], z_old), axis=-1))
        residual = jnp.mean((z_new[:, n_sf:] - z_old[:, n_sf:] - data.TIMESTEP * dynamics) ** 2)
        regularization = 1e-9 * l1_norm(params["latent_dynamics"])
        total = reconstruction + use_dynamics * residual + regularization
        return total, jnp.stack((reconstruction, residual, regularization))

    @jax.jit
    def train_step(params, opt_state, snapshots, mu, pairs, use_dynamics):
        (_, terms), grads = jax.value_and_grad(loss, has_aux=True)(params, snapshots, mu, pairs, use_dynamics)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, terms

    eval_loss = jax.jit(loss)
    n_nodes = snapshots.shape[-1] // 2
    if volumes is None:
        volumes = np.ones(n_nodes)
    node_weights = jnp.asarray(volumes / volumes.sum(), dtype=jnp.float32)

    @jax.jit
    def representation_errors(params, snapshots):
        error = (dre_model.decode(params, dre_model.encode(params, snapshots)) - snapshots) / scaling[0]
        return (
            jnp.sqrt(error[..., :n_nodes] ** 2 @ node_weights).mean(),
            jnp.sqrt(error[..., n_nodes:] ** 2 @ node_weights).mean(),
        )

    best_decoders = {}

    def keep_best_decoders(epoch):
        with jax.default_matmul_precision("highest"):
            errors = representation_errors(params, validation_snapshots)
        for name, error in zip(("decoder_sf", "decoder_oxygen"), errors):
            if float(error) < best_decoders.get(name, (np.inf,))[0]:
                best_decoders[name] = (float(error), params[name], epoch)

    def validation_loss(use_dynamics):
        terms = [
            eval_loss(params, validation_snapshots, validation_mu, validation_pairs[s : s + 256], use_dynamics)[1]
            for s in range(0, validation_pairs.shape[0], 256)
        ]
        return np.mean(np.asarray(jax.device_get(terms)), axis=0)

    history = {"training": [], "validation": []}
    number_of_updates = 0
    keep_best_decoders(epoch=0)
    for epoch in range(1, epochs + 1):
        use_dynamics = jnp.asarray(1.0 if epoch > 1 else 0.0, dtype=jnp.float32)
        order = rng.permutation(pairs.shape[0])
        terms = []
        for start in range(0, order.shape[0], BATCH_SIZE):
            batch = pairs[order[start : start + BATCH_SIZE]]
            params, opt_state, batch_terms = train_step(params, opt_state, snapshots, mu, batch, use_dynamics)
            terms.append(batch_terms)
            number_of_updates += 1
        history["training"].append(np.mean(np.asarray(jax.device_get(terms)), axis=0))

        if (epoch - 1) % VALIDATE_EVERY == 0:
            keep_best_decoders(epoch)
            history["validation"].append(validation_loss(use_dynamics))
            print(
                f"Epoch {epoch}: training {history['training'][-1]}, validation {history['validation'][-1]}",
                flush=True,
            )

    for name, (error, decoder, epoch) in best_decoders.items():
        params[name] = decoder
        print(f"kept the {name} of epoch {epoch}, validation error {error:.4g}")
    history = {key: np.array(value) for key, value in history.items()}
    history["decoder_epochs"] = np.array([epoch for _, _, epoch in best_decoders.values()])
    history["number_of_updates"] = number_of_updates
    history["training_time_s"] = time.time() - start_time
    return params, history
