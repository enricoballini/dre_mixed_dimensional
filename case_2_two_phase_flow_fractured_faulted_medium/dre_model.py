import pickle
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import data
from networks import apply_linear, apply_mlp, init_linear, init_mlp, prelu

LATENT_SIZE = 3
NUMBER_OF_PARAMETERS = 2

SATURATION_DOFS = np.load(data.DATA / "0" / "dofs_constraint.npy").astype(int)
NUMBER_OF_DOFS = int(np.load(data.DATA / "0" / "dofs_tot.npy"))
PRESSURE_DOFS = np.setdiff1d(np.arange(NUMBER_OF_DOFS), SATURATION_DOFS)


def init_decoder(n_in, n_hidden, n_out, key):
    key_1, key_hidden, key_2 = jax.random.split(key, 3)

    def slope():
        return jnp.asarray(0.25, dtype=jnp.float32)  # one buffer per weight

    return {
        "l_1": init_linear(n_in, n_hidden, key_1),
        "act_1": slope(),
        "l_hidden": init_linear(n_hidden, n_hidden, key_hidden),
        "act_hidden": slope(),
        "l_2": init_linear(n_hidden, n_out, key_2),
        "act_pressure": slope(),
    }


def initial_params(seed):
    key_encoder, key_decoder, key_dynamics = jax.random.split(jax.random.PRNGKey(seed + 1), 3)
    return {
        "encoder": init_mlp([NUMBER_OF_DOFS, LATENT_SIZE], key_encoder),
        "decoder": init_decoder(LATENT_SIZE, 100, NUMBER_OF_DOFS, key_decoder),
        "latent_dynamics": init_mlp(
            [NUMBER_OF_PARAMETERS + LATENT_SIZE] + [20] * 5 + [LATENT_SIZE],
            key_dynamics,
            final_activation=True,
        ),
    }


def relaxed_hardtanh(x):
    xa, xb, xc, xd = -10.0, 0.0, 1.0, 11.0
    ya, yb, yc, yd = -1.0, 0.0, 1.0, 2.0
    slope_ab = (yb - ya) / (xb - xa)
    slope_bc = (yc - yb) / (xc - xb)
    slope_cd = (yd - yc) / (xd - xc)
    return (
        ya * (x <= xa)
        + (ya + slope_ab * (x - xa)) * ((x > xa) & (x <= xb))
        + (yb + slope_bc * (x - xb)) * ((x > xb) & (x <= xc))
        + (yc + slope_cd * (x - xc)) * ((x > xc) & (x <= xd))
        + yd * (x > xd)
    )


def encode(params, u):
    return apply_mlp(params["encoder"], u)


def decode(params, z, clip):
    decoder = params["decoder"]
    y = prelu(apply_linear(decoder["l_1"], z), decoder["act_1"])
    y = prelu(apply_linear(decoder["l_hidden"], y), decoder["act_hidden"])
    y = apply_linear(decoder["l_2"], y)
    saturation = y[..., SATURATION_DOFS]
    saturation = jnp.clip(saturation, 0.0, 1.0) if clip else relaxed_hardtanh(saturation)
    pressure = prelu(y[..., PRESSURE_DOFS], decoder["act_pressure"])
    return y.at[..., SATURATION_DOFS].set(saturation).at[..., PRESSURE_DOFS].set(pressure)


def latent_dynamics(params, mu_scaled, z):
    return apply_mlp(params["latent_dynamics"], jnp.concatenate((mu_scaled, z), axis=-1))


@partial(jax.jit, static_argnames="number_of_steps")
def rollout(params, scaling, timestep, u_0, mu, number_of_steps):
    A, b, A_mu, b_mu = scaling
    mu_scaled = mu * A_mu + b_mu

    def step(z, _):
        z = z + timestep * latent_dynamics(params, mu_scaled, z)
        return z, z

    z_0 = encode(params, u_0 * A + b)
    _, z = jax.lax.scan(step, z_0, None, length=number_of_steps)
    z = jnp.concatenate((z_0[None], z), axis=0)
    return (decode(params, z, clip=True) - b) / A


def save(folder, params, scaling):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "model.pkl", "wb") as file:
        pickle.dump(jax.tree_util.tree_map(np.asarray, {"params": params, "scaling": scaling}), file)


def load(folder):
    with open(folder / "model.pkl", "rb") as file:
        model = jax.tree_util.tree_map(jnp.asarray, pickle.load(file))
    return model["params"], model["scaling"]
