import jax
import jax.numpy as jnp
import numpy as np


def init_linear(n_in, n_out, key):
    weights = np.sqrt(2.0 / n_in) * jax.random.normal(key, (n_in, n_out), dtype=jnp.float32)
    return {"w": weights, "b": jnp.zeros((n_out,), dtype=jnp.float32)}


def apply_linear(layer, x):
    return jnp.matmul(x, layer["w"]) + layer["b"]


def prelu(x, slope):
    return jnp.where(x >= 0.0, x, slope * x)


def init_mlp(sizes, key, final_activation=False):
    keys = jax.random.split(key, len(sizes) - 1)
    layers = [init_linear(n_in, n_out, k) for n_in, n_out, k in zip(sizes[:-1], sizes[1:], keys)]
    for layer in layers if final_activation else layers[:-1]:
        layer["a"] = jnp.asarray(0.25, dtype=jnp.float32)
    return {"layers": layers}


def apply_mlp(mlp, x):
    for layer in mlp["layers"]:
        x = apply_linear(layer, x)
        if "a" in layer:
            x = prelu(x, layer["a"])
    return x


def l1_norm(params):
    return sum(jnp.sum(jnp.abs(leaf)) for leaf in jax.tree_util.tree_leaves(params))


def number_of_weights(params):
    return sum(leaf.size for leaf in jax.tree_util.tree_leaves(params))
