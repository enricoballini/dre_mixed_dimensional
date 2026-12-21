import json
import sys
import time

import jax
import numpy as np

import data
import dre_model
import evaluation
import training

seed = int(sys.argv[1])
folder = data.RESULTS / f"pod_seed{seed}"

training_set, validation_set, scaling = data.training_data()
params = dre_model.initial_params(training_set[0], seed, scale_extra=0.0)
start_time = time.time()
params, history = training.train(
    params, training_set, validation_set, scaling, seed, decoder_learning_rate_factor=0
)
training_time = time.time() - start_time
dre_model.save(folder, params, scaling)
np.savez(folder / "history.npz", **history)

with jax.default_matmul_precision("highest"):
    solve = dre_model.online_rom(*dre_model.load(folder), data.lq_coefficients())
    u_fom, mu = data.load_runs("test")
    u_fom = u_fom.astype(np.float32)
    u_rom = np.stack([np.asarray(solve(u_0, m)) for m, u_0 in zip(mu.astype(np.float32), u_fom[:, 0])])
errors = evaluation.errors(u_rom, u_fom, data.volumes())
np.savez(folder / "errors.npz", **{f"test_{key}": value for key, value in errors.items()})
with open(folder / "summary.json", "w") as file:
    json.dump({"training_time_s": training_time}, file, indent=1)
