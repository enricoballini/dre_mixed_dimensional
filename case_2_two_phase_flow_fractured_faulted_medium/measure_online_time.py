import time

import jax.numpy as jnp
import numpy as np

import data
import dre_model

params, scaling = dre_model.load(data.DATA.parent / "results" / "dre_seed0")
timestep = data.timestep()
times = data.training_times()


def rollout_not_compiled(u_0, mu, time_final):
    A, b, A_mu, b_mu = scaling
    weights = jnp.asarray([1.0], dtype=jnp.float32)
    mu = jnp.asarray(mu, dtype=jnp.float32).reshape(-1) * A_mu + b_mu
    u_0 = jnp.asarray(u_0, dtype=jnp.float32)
    A_inverse = 1.0 / A
    z = [dre_model.encode(params, u_0 * A + b)]
    u = [(dre_model.decode(params, z[0], clip=True) - b) * A_inverse]
    for i in range(int(round(float(time_final) / timestep))):
        old = jnp.stack(z[i : i + 1], axis=0)
        inputs = jnp.concatenate((jnp.broadcast_to(mu[None, :], (1, mu.shape[0])), old), axis=1)
        dynamics = jnp.einsum("ij,i->j", dre_model.apply_mlp(params["latent_dynamics"], inputs), weights)
        z.append(jnp.einsum("ij,i->j", old, weights) + timestep * dynamics)
        u.append((dre_model.decode(params, z[-1], clip=True) - b) * A_inverse)
    return jnp.stack(u, axis=0)


milliseconds = []
for i in data.dataset_ids("training"):
    states, mu = data.load_runs([i], times[:1])
    start = time.time()
    rollout_not_compiled(states[0, 0], mu[0], times[-1])
    milliseconds.append(1000 * (time.time() - start) / len(times))
np.savetxt(data.DATA.parent / "results" / "online_time_ms.txt", milliseconds)
print(f"mean time per timestep: {np.mean(milliseconds):.3f} ms")
