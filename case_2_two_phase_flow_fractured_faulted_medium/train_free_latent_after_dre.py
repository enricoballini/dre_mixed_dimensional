import sys

import numpy as np
import optax

import data
import dre_model
from training import free_latent_loss, train, trajectories

EPOCHS, BATCH_SIZE = 21, 1
seed = int(sys.argv[1])
dre_folder = data.DATA.parent / "results" / f"dre_seed{seed}"
folder = dre_folder / "free_latent_after_dre"

params, scaling = dre_model.load(dre_folder)
loss = free_latent_loss(scaling, data.timestep())
params, history = train(
    loss, params, optax.adam(2e-5), trajectories("training"), trajectories("validation"), BATCH_SIZE, EPOCHS, seed
)
dre_model.save(folder, params, scaling)
np.savez(folder / "history.npz", **history)
