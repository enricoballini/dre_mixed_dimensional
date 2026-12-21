import pickle

import jax
import jax.numpy as jnp
import numpy as np
from sklearn.utils.extmath import randomized_svd

from networks import apply_linear, apply_mlp, init_linear, init_mlp, prelu

LATENT_SIZE_SF = 9
LATENT_SIZE_OXYGEN = 9
SIZE_HIDDEN_DECODER = 200
SIZE_HIDDEN_DYNAMICS = 64
NUMBER_OF_PARAMETERS = 3


def lq_decrement(oxygen, lq):
    oxygen = jnp.maximum(oxygen, 0.0)
    weight = oxygen / (oxygen + lq["p_half"])
    alpha = lq["alpha_inf"] * weight + lq["alpha_0"] * (1.0 - weight)
    sqrt_beta = lq["sqrt_beta_inf"] * weight + lq["sqrt_beta_0"] * (1.0 - weight)
    dose = lq["dose"]
    return -(alpha * dose + sqrt_beta**2 * dose**2) / np.log(10.0)


def apply_decoder(decoder, x):
    y = prelu(apply_linear(decoder["l_1"], x), decoder["act_1"])
    y = prelu(apply_linear(decoder["l_2"], y), decoder["act_2"])
    return prelu(apply_linear(decoder["l_3"], y), decoder["act_3"])


def pca_autoencoder(snapshots, latent_size, key, scale_extra=1e-2):
    flat = snapshots.reshape(-1, snapshots.shape[-1])
    mean = flat.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = flat - mean
    _, _, modes = randomized_svd(centered, n_components=latent_size, n_oversamples=30, n_iter=6, random_state=0)
    modes = modes.astype(np.float32)
    offset = 3 * np.abs(centered @ modes.T).max(axis=0)
    del centered

    key_1, _ = jax.random.split(key)
    w_1 = scale_extra * init_linear(latent_size, SIZE_HIDDEN_DECODER, key_1)["w"]
    w_3 = jnp.zeros((SIZE_HIDDEN_DECODER, modes.shape[1]), dtype=jnp.float32)
    one = jnp.asarray(1.0, dtype=jnp.float32)
    encoder = {"w": jnp.asarray(modes.T), "b": jnp.asarray(-mean @ modes.T)}
    decoder = {
        "l_1": {
            "w": w_1.at[:, :latent_size].set(jnp.eye(latent_size, dtype=jnp.float32)),
            "b": jnp.zeros((SIZE_HIDDEN_DECODER,), dtype=jnp.float32).at[:latent_size].set(offset),
        },
        "act_1": one,
        "l_2": {
            "w": jnp.eye(SIZE_HIDDEN_DECODER, dtype=jnp.float32),
            "b": jnp.zeros((SIZE_HIDDEN_DECODER,), dtype=jnp.float32),
        },
        "act_2": one,
        "l_3": {
            "w": w_3.at[:latent_size].set(jnp.asarray(modes)),
            "b": jnp.asarray(mean - offset @ modes),
        },
        "act_3": one,
    }
    return encoder, decoder


def initial_params(snapshots, seed, scale_extra=1e-2):
    n_nodes = snapshots.shape[-1] // 2
    key_sf, key_oxygen = jax.random.split(jax.random.PRNGKey(seed + 2))
    encoder_sf, decoder_sf = pca_autoencoder(snapshots[..., :n_nodes], LATENT_SIZE_SF, key_sf, scale_extra)
    encoder_oxygen, decoder_oxygen = pca_autoencoder(
        snapshots[..., n_nodes:], LATENT_SIZE_OXYGEN, key_oxygen, scale_extra
    )
    key_dynamics = jax.random.split(jax.random.split(jax.random.PRNGKey(seed + 1), 5)[4], 1)[0]
    sizes = [NUMBER_OF_PARAMETERS + LATENT_SIZE_SF + LATENT_SIZE_OXYGEN] + [SIZE_HIDDEN_DYNAMICS] * 5
    return {
        "encoder_sf": encoder_sf,
        "encoder_oxygen": encoder_oxygen,
        "decoder_sf": decoder_sf,
        "decoder_oxygen": decoder_oxygen,
        "latent_dynamics": init_mlp(sizes + [LATENT_SIZE_OXYGEN], key_dynamics, final_activation=True),
    }


def encode(params, u):
    n_nodes = u.shape[-1] // 2
    z_sf = apply_linear(params["encoder_sf"], u[..., :n_nodes])
    z_oxygen = apply_linear(params["encoder_oxygen"], u[..., n_nodes:])
    return jnp.concatenate((z_sf, z_oxygen), axis=-1)


def decode(params, z):
    return jnp.concatenate(
        (
            apply_decoder(params["decoder_sf"], z[..., :LATENT_SIZE_SF]),
            apply_decoder(params["decoder_oxygen"], z[..., LATENT_SIZE_SF:]),
        ),
        axis=-1,
    )


def known_increment(params, z, scaling, lq):
    A, b, _, _ = scaling
    n_nodes = A.shape[0] // 2
    oxygen = (apply_decoder(params["decoder_oxygen"], z[..., LATENT_SIZE_SF:]) - b[n_nodes:]) / A[n_nodes:]
    return (A[:n_nodes] * lq_decrement(oxygen, lq)) @ params["encoder_sf"]["w"]


def latent_step(params, z, mu_scaled, scaling, lq, timestep):
    mu = jnp.broadcast_to(mu_scaled, z.shape[:-1] + mu_scaled.shape[-1:])
    z_sf = z[..., :LATENT_SIZE_SF] + timestep * known_increment(params, z, scaling, lq)
    z_oxygen = z[..., LATENT_SIZE_SF:] + timestep * apply_mlp(
        params["latent_dynamics"], jnp.concatenate((mu, z), axis=-1)
    )
    return jnp.concatenate((z_sf, z_oxygen), axis=-1)


def rollout_of_scaled_states(params, u_0, mu_scaled, scaling, lq, timestep, number_of_steps):
    z_0 = encode(params, u_0)

    def body(z, _):
        z = latent_step(params, z, mu_scaled, scaling, lq, timestep)
        return z, decode(params, z)

    _, u = jax.lax.scan(body, z_0, None, length=number_of_steps)
    return jnp.moveaxis(jnp.concatenate((decode(params, z_0)[None], u), axis=0), 0, -2)


rollout = jax.jit(rollout_of_scaled_states, static_argnums=(6,))


def online_rom(params, scaling, lq):
    A, b, A_mu, b_mu = scaling
    A_inverse = 1.0 / A

    def solve(u_0, mu):
        mu = jnp.asarray(mu, dtype=jnp.float32).reshape(-1) * A_mu + b_mu
        u_0 = jnp.asarray(u_0, dtype=jnp.float32) * A + b
        u = rollout(params, u_0, mu, scaling, lq, 1.0, 15)
        return (u - b) * A_inverse

    return solve


def save(folder, params, scaling):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "model.pkl", "wb") as file:
        pickle.dump(jax.tree_util.tree_map(np.asarray, {"params": params, "scaling": scaling}), file)


def load(folder):
    with open(folder / "model.pkl", "rb") as file:
        model = jax.tree_util.tree_map(jnp.asarray, pickle.load(file))
    return model["params"], model["scaling"]
