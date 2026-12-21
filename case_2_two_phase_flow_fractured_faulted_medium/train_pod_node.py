import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from sklearn.utils.extmath import randomized_svd

import data
import dre_model
import evaluation
from networks import apply_mlp, init_mlp, l1_norm

LATENT_SIZES = (3, 6, 12, 24, 48, 96)
WIDTHS = (20, 100)
DRE_SIZE = (3, 20)
EPOCHS, BATCH_SIZE, LEARNING_RATE, DECAY_EPOCH = 501, 16, 1e-3, 100

seed = int(sys.argv[1])
results = data.DATA.parent / "results"
folder = results / f"pod_seed{seed}"
folder.mkdir(parents=True, exist_ok=True)
search_pairs = [(n, width) for n in LATENT_SIZES for width in WIDTHS]
if seed != 0:
    with open(results / "pod_seed0" / "summary.json") as file:
        selected = json.load(file)["selected"]
    search_pairs = [DRE_SIZE, (selected["n"], selected["width"])]

scaling = data.scaling()
A, b, A_mu, b_mu = scaling
timestep = data.timestep()


def load(name, times):
    states, mu = data.load_runs(data.dataset_ids(name), times)
    return states.astype(np.float32), mu.astype(np.float32)


def pod_params(mean, modes, width):
    n = modes.shape[0]
    identity = {"w": jnp.eye(n), "b": jnp.zeros(n)}
    one = jnp.asarray(1.0)
    key = jax.random.split(jax.random.PRNGKey(seed + 1), 3)[2]
    return {
        "encoder": {"layers": [{"w": jnp.asarray(modes.T), "b": jnp.asarray(-mean @ modes.T)}]},
        "decoder": {
            "l_1": identity,
            "act_1": one,
            "l_hidden": identity,
            "act_hidden": one,
            "l_2": {"w": jnp.asarray(modes), "b": jnp.asarray(mean)},
            "act_pressure": one,
        },
        "latent_dynamics": init_mlp(
            [dre_model.NUMBER_OF_PARAMETERS + n] + [width] * 5 + [n], key, final_activation=True
        ),
    }


def train_latent_dynamics(params, z, mu_scaled):
    x = np.concatenate(
        (np.broadcast_to(mu_scaled[:, None], z[:, :-1].shape[:2] + mu_scaled.shape[1:]), z[:, :-1]),
        axis=-1,
    ).reshape(-1, mu_scaled.shape[1] + z.shape[-1])
    dz = (z[:, 1:] - z[:, :-1]).reshape(-1, z.shape[-1])
    n_full, n_batches = x.shape[0] // BATCH_SIZE, int(np.ceil(x.shape[0] / BATCH_SIZE))
    optimizer = optax.adam(optax.piecewise_constant_schedule(LEARNING_RATE, {DECAY_EPOCH * n_batches: 0.1}))

    def loss(network, x, dz):
        residual = dz - timestep * apply_mlp(network, x)
        return jnp.mean(residual**2) + 1e-9 * l1_norm(network)

    def step(state, batch):
        network, optimizer_state = state
        updates, optimizer_state = optimizer.update(jax.grad(loss)(network, *batch), optimizer_state, network)
        return (optax.apply_updates(network, updates), optimizer_state), None

    @jax.jit
    def epoch(state, x, dz, order):
        full = order[: n_full * BATCH_SIZE].reshape(n_full, BATCH_SIZE)
        state, _ = jax.lax.scan(step, state, (x[full], dz[full]))
        if n_full < n_batches:
            last = order[n_full * BATCH_SIZE :]
            state, _ = step(state, (x[last], dz[last]))
        return state

    rng = np.random.default_rng(seed)
    state = (params["latent_dynamics"], optimizer.init(params["latent_dynamics"]))
    x, dz = jnp.asarray(x), jnp.asarray(dz)
    for _ in range(EPOCHS):
        state = epoch(state, x, dz, jnp.asarray(rng.permutation(x.shape[0])))
    return {**params, "latent_dynamics": state[0]}


def rollout(params, u_0, mu, number_of_steps):
    with jax.default_matmul_precision("highest"):
        u = dre_model.rollout(params, scaling, timestep, u_0, mu, number_of_steps)
    return np.swapaxes(np.asarray(u), 0, 1)


training_times, test_times = data.training_times(), data.test_times()
states, mu = load("training", training_times)
states_scaled = states * A + b
flat = states_scaled.reshape(-1, states_scaled.shape[-1])
mean = flat.mean(axis=0, dtype=np.float64).astype(np.float32)
_, _, all_modes = randomized_svd(
    flat - mean, n_components=max(LATENT_SIZES), n_oversamples=30, n_iter=6, random_state=0
)
all_modes = all_modes.astype(np.float32)
validation, mu_validation = load("validation", training_times)
saturation = evaluation.variables()["S"]

search, trained = [], {}
for n, width in search_pairs:
    start = time.perf_counter()
    z = (states_scaled - mean) @ all_modes[:n].T
    params = train_latent_dynamics(pod_params(mean, all_modes[:n], width), z, mu * A_mu + b_mu)
    training_time = time.perf_counter() - start
    u = rollout(params, validation[:, 0], mu_validation, len(training_times) - 1)
    error = float(evaluation.relative_errors(u, validation, saturation)[:, 1:].mean())
    search.append({"n": n, "width": width, "validation_error": error, "training_time_s": training_time})
    trained[(n, width)] = params
    print(search[-1], flush=True)
best = min(search, key=lambda s: s["validation_error"])

test, mu_test = load("test", test_times)
for name, pair in (("errors", (best["n"], best["width"])), ("errors_same_size_as_dre", DRE_SIZE)):
    params = trained[pair]
    u = rollout(params, test[:, 0], mu_test, len(test_times) - 1)
    errors = evaluation.test_errors(u, test)
    with jax.default_matmul_precision("highest"):
        z = dre_model.encode(params, test * A + b)
        decoded = np.asarray(dre_model.decode(params, z, clip=True))
    errors["reconstruction_S"] = evaluation.relative_errors((decoded - b) / A, test, saturation)
    np.savez(folder / f"{name}.npz", times=test_times, **errors)
with open(folder / "summary.json", "w") as file:
    json.dump({"selected": best, "search": search}, file, indent=1)
