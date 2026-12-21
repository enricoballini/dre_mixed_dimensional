import sys
from pathlib import Path

import jax
import numpy as np

import data
import dre_model
import evaluation

jax.config.update("jax_default_matmul_precision", "highest")

folder = Path(sys.argv[1])
params, scaling = dre_model.load(folder)
A, b, _, _ = (np.asarray(x) for x in scaling)


def solutions(name, times):
    u_fom, mu = data.load_runs(data.dataset_ids(name), times)
    u_fom, mu = u_fom.astype(np.float32), mu.astype(np.float32)
    u_rom = dre_model.rollout(params, scaling, data.timestep(), u_fom[:, 0], mu, len(times) - 1)
    return u_fom, np.swapaxes(np.asarray(u_rom), 0, 1).copy()


times = data.test_times()
test_fom, test_rom = solutions("test", times)
if "free_latent_only" in str(folder):
    test_rom[:, 0] = test_fom[:, 0]  # given initial state
errors = evaluation.test_errors(test_rom, test_fom)

validation_fom, validation_rom = solutions("validation", data.training_times())
saturation = evaluation.variables()["S"]
errors["validation_S"] = evaluation.relative_errors(validation_rom, validation_fom, saturation)[:, 1:].mean()

decoded = np.asarray(dre_model.decode(params, dre_model.encode(params, test_fom * A + b), clip=True))
errors["reconstruction_S"] = evaluation.relative_errors((decoded - b) / A, test_fom, saturation)
np.savez(folder / "errors.npz", times=times, **errors)
