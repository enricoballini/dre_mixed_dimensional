import sys

import numpy as np
import optax

import data
import dre_model
from training import free_latent_loss, train, trajectories

EPOCHS, BATCH_SIZE = 801, 1
seed = int(sys.argv[1])
folder = data.DATA.parent / "results" / f"free_latent_only_seed{seed}"

scaling = data.scaling()
training_set, validation_set = trajectories("training"), trajectories("validation")
schedule = optax.piecewise_constant_schedule(5e-3, {101 * len(training_set[0]): 0.1})
params, history = train(
    free_latent_loss(scaling, data.timestep()),
    dre_model.initial_params(seed),
    optax.adam(schedule),
    training_set,
    validation_set,
    BATCH_SIZE,
    EPOCHS,
    seed,
)
dre_model.save(folder, params, scaling)
np.savez(folder / "history.npz", **history)
