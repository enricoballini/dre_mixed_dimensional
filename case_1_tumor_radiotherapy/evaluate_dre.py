import sys
from pathlib import Path

import jax
import numpy as np

import data
import dre_model
import evaluation

jax.config.update("jax_default_matmul_precision", "highest")  # no TF32

folder = Path(sys.argv[1])
params, scaling = dre_model.load(folder)
lq = data.lq_coefficients()


def solve_batch(u_0, mu):
    return dre_model.rollout(params, u_0, mu, scaling, lq, data.TIMESTEP, data.NUMBER_OF_FRACTIONS)


np.savez(folder / "errors.npz", **evaluation.rom_errors(solve_batch, scaling))
